"""Parametric hull geometry and the meshes built from it.

Half-breadth:  y(x, z) = B/2 * fx(x) * fz(z)
    fx: fine bow (exponent 2.2), fuller stern (exponent 4)
    fz: nearly flat bottom (exponent 4) below the waterline, wall-sided above
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .config import Ship

Mesh = tuple[np.ndarray, np.ndarray]  # (vertices (n, 3), faces (m, 3 or 4))

BOOT_TOP = 0.25        # antifouling paint line above the waterline [m]
BULWARK_HEIGHT = 0.9
BULWARK_THICKNESS = 0.12


def half_breadth(ship: Ship, x, z):
    xi = 2.0 * np.asarray(x) / ship.length
    p = np.where(xi >= 0, 2.2, 4.0)
    fx = np.clip(1.0 - np.abs(xi) ** p, 0.0, None) ** 0.5
    zeta = np.clip(-np.asarray(z) / ship.draft, 0.0, None)   # 0 at waterline, 1 at keel
    fz = np.clip(1.0 - zeta**4, 0.0, None) ** 0.5
    return 0.5 * ship.beam * fx * fz


# ----------------------------------------------------------------------------
# Low-level mesh helpers
# ----------------------------------------------------------------------------
def _x_stations(ship: Ship, n: int) -> np.ndarray:
    """Cosine spacing: denser near bow and stern."""
    return -0.5 * ship.length * np.cos(np.linspace(0, np.pi, n))


def _underwater_levels(ship: Ship, n: int) -> np.ndarray:
    """Keel (-T) to waterline (0), denser near the waterline."""
    return -ship.draft * np.cos(np.linspace(0, np.pi / 2, n))


def _grid_quads(nx: int, nz: int, offset: int = 0, flip: bool = False) -> np.ndarray:
    i, j = np.meshgrid(np.arange(nx - 1), np.arange(nz - 1), indexing="ij")
    a = offset + i * nz + j
    quads = np.stack([a, a + nz, a + nz + 1, a + 1], axis=-1).reshape(-1, 4)
    return quads[:, [0, 3, 2, 1]] if flip else quads


def _mirror(points: np.ndarray) -> np.ndarray:
    return points * np.array([1.0, -1.0, 1.0])


def _side_shell(ship: Ship, xs, zs, inset: float = 0.0) -> Mesh:
    """Port + starboard shell over the (xs, zs) grid, normals pointing outwards."""
    X, Z = np.meshgrid(xs, zs, indexing="ij")
    Y = np.clip(half_breadth(ship, X, Z) - inset, 0.0, None)
    port = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=1)
    quads = np.vstack([_grid_quads(*X.shape), _grid_quads(*X.shape, offset=len(port), flip=True)])
    return np.vstack([port, _mirror(port)]), quads


def _strip(p: np.ndarray, q: np.ndarray) -> Mesh:
    """Quad strip between two polylines of equal length."""
    n = len(p)
    i = np.arange(n - 1)
    return np.vstack([p, q]), np.stack([i, i + 1, n + i + 1, n + i], axis=1)


def _merge(*meshes: Mesh) -> Mesh:
    verts, faces, offset = [], [], 0
    for v, f in meshes:
        verts.append(v)
        faces.append(f + offset)
        offset += len(v)
    return np.vstack(verts), np.vstack(faces)


def _triangulate(mesh: Mesh) -> Mesh:
    verts, quads = mesh
    tris = np.vstack([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])
    a, b, c = (verts[tris[:, k]] for k in range(3))
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    return verts, tris[area > 1e-9]


def _two_sided(mesh: Mesh) -> Mesh:
    """MuJoCo culls back faces: duplicate vertices so both sides get their own normals."""
    verts, tris = mesh
    return np.vstack([verts, verts]), np.vstack([tris, tris[:, ::-1] + len(verts)])


def _waterline(ship: Ship, z: float, nx: int, inset: float = 0.0) -> np.ndarray:
    xs = _x_stations(ship, nx)
    ys = np.clip(half_breadth(ship, xs, np.full_like(xs, z)) - inset, 0.0, None)
    return np.stack([xs, ys, np.full_like(xs, z)], axis=1)


def _deck(ship: Ship, z: float, nx: int = 81) -> Mesh:
    port = _waterline(ship, z, nx)
    return _strip(port, _mirror(port))


def _bulwark_cap(ship: Ship, z: float, width: float, nx: int = 81) -> Mesh:
    outer, inner = _waterline(ship, z, nx), _waterline(ship, z, nx, inset=width)
    return _merge(_strip(outer, inner), _strip(_mirror(outer), _mirror(inner)))


# ----------------------------------------------------------------------------
# Public meshes
# ----------------------------------------------------------------------------
def capytaine_mesh(ship: Ship, nx: int = 61, nz: int = 14):
    """Wetted hull (keel to waterline) for the BEM solver."""
    import capytaine as cpt

    verts, faces = _side_shell(ship, _x_stations(ship, nx), _underwater_levels(ship, nz))
    mesh = cpt.Mesh(verts, faces, name="hull")
    if mesh.volume < 0:  # make sure normals point outwards
        mesh = cpt.Mesh(verts, faces[:, ::-1], name="hull")
    return mesh


def closed_hull(ship: Ship, nx: int = 41, nz_under: int = 10, nz_above: int = 4) -> Mesh:
    """Watertight triangulated hull (shell + flat deck), e.g. for STL export."""
    zs = np.concatenate([_underwater_levels(ship, nz_under),
                         np.linspace(0, ship.z_deck, nz_above + 1)[1:]])
    shell = _side_shell(ship, _x_stations(ship, nx), zs)
    return _triangulate(_merge(shell, _deck(ship, ship.z_deck, nx)))


def visual_parts(ship: Ship, nx: int = 81) -> dict[str, Mesh]:
    """Two-sided triangle meshes for rendering, keyed by part name."""
    xs = _x_stations(ship, nx)
    zd, zb = ship.z_deck, ship.z_deck + BULWARK_HEIGHT
    bottom_z = np.concatenate([_underwater_levels(ship, 10), np.linspace(0, BOOT_TOP, 3)[1:]])
    parts = {
        "hull_bottom": _side_shell(ship, xs, bottom_z),
        "hull_side": _side_shell(ship, xs, np.linspace(BOOT_TOP, zd, 5)),
        "bulwark": _side_shell(ship, xs, np.linspace(zd, zb, 3)),
        "bulwark_in": _side_shell(ship, xs, np.linspace(zd, zb, 3), inset=BULWARK_THICKNESS),
        "bulwark_top": _bulwark_cap(ship, zb, BULWARK_THICKNESS, nx),
        "deck": _deck(ship, zd + 0.01, nx),
    }
    return {name: _two_sided(_triangulate(mesh)) for name, mesh in parts.items()}


def write_stl(path: str | Path, mesh: Mesh, name: str = "hull") -> None:
    """Write an ASCII STL file."""
    verts, tris = mesh
    a, b, c = (verts[tris[:, k]] for k in range(3))
    normals = np.cross(b - a, c - a)
    normals /= np.linalg.norm(normals, axis=1, keepdims=True) + 1e-12
    lines = [f"solid {name}"]
    for n, *vs in zip(normals, a, b, c):
        lines += [f" facet normal {n[0]:e} {n[1]:e} {n[2]:e}", "  outer loop"]
        lines += [f"   vertex {v[0]:e} {v[1]:e} {v[2]:e}" for v in vs]
        lines += ["  endloop", " endfacet"]
    lines.append(f"endsolid {name}")
    Path(path).write_text("\n".join(lines) + "\n")
