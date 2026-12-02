"""Frequency-domain hydrodynamics with Capytaine.

The locked Stewart platform is lumped into the ship's mass and inertia. Radiation and
diffraction are solved over a frequency sweep and the 6-DOF RAOs are computed, with
extra viscous roll damping (potential flow alone underestimates it).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

import capytaine as cpt
import numpy as np
import xarray as xr

from .config import DOF_NAMES, Config
from .hull import capytaine_mesh
from .mass import ShipMassProperties, locked_stewart, ship_mass_properties
from .rao import RaoTable

LID_DEPTH = 0.02  # interior lid just below the waterline, removes irregular frequencies


@dataclass
class BemResult:
    dataset: xr.Dataset
    rao: xr.DataArray            # dims: omega, wave_direction, radiating_dof
    roll_viscous_damping: float  # B44 [N m s]
    roll_natural_omega: float

    def rao_table(self) -> RaoTable:
        r = self.rao.transpose("omega", "wave_direction", "radiating_dof")
        return RaoTable(r.values, r.omega.values, r.wave_direction.values)


def build_body(cfg: Config) -> tuple[cpt.FloatingBody, ShipMassProperties]:
    mesh = capytaine_mesh(cfg.ship)
    mp = ship_mass_properties(cfg, mesh.volume, mesh.center_of_buoyancy, locked_stewart())

    body = cpt.FloatingBody(
        mesh=mesh,
        lid_mesh=mesh.generate_lid(z=-LID_DEPTH),
        dofs=cpt.rigid_body_dofs(rotation_center=mp.com),
        center_of_mass=mp.com,
        mass=mp.m_total,
        name="ship",
    )
    body.inertia_matrix = body.add_dofs_labels_to_matrix(mp.mass_matrix)
    body.hydrostatic_stiffness = body.compute_hydrostatic_stiffness(rho=cfg.env.rho, g=cfg.env.g)
    return body, mp


def solve(cfg: Config, body: cpt.FloatingBody) -> BemResult:
    omegas = cfg.omegas()
    test_matrix = xr.Dataset(coords={
        "omega": omegas,
        "wave_direction": np.deg2rad(cfg.wave.directions_deg),
        "radiating_dof": list(body.dofs),
        "water_depth": [cfg.env.water_depth],
        "rho": [cfg.env.rho],
        "g": [cfg.env.g],
    })
    ds = cpt.BEMSolver().fill_dataset(test_matrix, body, progress_bar=True)

    b44, w_roll = _viscous_roll_damping(cfg, body, ds)
    dissipation = np.zeros((6, 6))
    dissipation[3, 3] = b44
    rao = cpt.post_pro.rao(ds, dissipation=body.add_dofs_labels_to_matrix(dissipation))
    return BemResult(ds, rao, b44, w_roll)


def _viscous_roll_damping(cfg: Config, body: cpt.FloatingBody, ds: xr.Dataset) -> tuple[float, float]:
    """B44 = 2 * zeta * sqrt((I44 + A44) * C44), evaluated at the roll natural frequency."""
    omegas = ds.omega.values
    a44 = ds.added_mass.sel(radiating_dof="Roll", influenced_dof="Roll").values
    i44 = float(np.asarray(body.inertia_matrix)[3, 3])
    c44 = float(np.asarray(body.hydrostatic_stiffness)[3, 3])
    w_roll = np.sqrt(c44 / (i44 + a44))
    i_res = np.argmin(np.abs(omegas - w_roll))
    b44 = 2 * cfg.ship.roll_damping_ratio * np.sqrt((i44 + a44[i_res]) * c44)
    return float(b44), float(w_roll[i_res])


# ----------------------------------------------------------------------------
# Reporting
# ----------------------------------------------------------------------------
def print_body_summary(cfg: Config, body: cpt.FloatingBody, mp: ShipMassProperties) -> None:
    s = cfg.ship
    C, M = np.asarray(body.hydrostatic_stiffness), mp.mass_matrix
    print("=== Ship + locked Stewart platform ===")
    print(f"  L x B x T     : {s.length} x {s.beam} x {s.draft} m, {body.mesh.nb_faces} panels")
    print(f"  Displacement  : {mp.m_total / 1e3:.1f} t (Stewart: {mp.m_stewart:.1f} kg)")
    print(f"  CoG           : {np.round(mp.com, 3)}")
    print(f"  CoB           : {np.round(mp.cob, 3)}")
    print(f"  GM_T = {body.transversal_metacentric_height:.2f} m, "
          f"GM_L = {body.longitudinal_metacentric_height:.1f} m")
    for i in (2, 3, 4):
        print(f"  T_n({DOF_NAMES[i]}) ~ {2 * np.pi / np.sqrt(C[i, i] / M[i, i]):.2f} s (dry, no added mass)")
    print(f"\n=== Design wave: lambda = {cfg.wave.wavelength} m -> "
          f"omega = {cfg.wave_omega:.4f} rad/s, T = {cfg.wave_period:.3f} s")


def print_rao_at_design_wave(cfg: Config, res: BemResult) -> None:
    print(f"  Roll natural frequency ~ {res.roll_natural_omega:.3f} rad/s "
          f"(T = {2 * np.pi / res.roll_natural_omega:.2f} s), "
          f"added viscous B44 = {res.roll_viscous_damping:.3e} N m s")
    print(f"\n=== RAO at lambda = {cfg.wave.wavelength} m (omega = {cfg.wave_omega:.3f} rad/s) ===")
    table = res.rao_table()
    for beta in cfg.wave.directions_deg:
        rao, _, _ = table.nearest(cfg.wave_omega, beta)
        print(f"  Wave direction {beta:5.0f} deg:")
        for k, (name, v) in enumerate(zip(DOF_NAMES, rao)):
            mag, unit = (abs(v), "m/m  ") if k < 3 else (np.degrees(abs(v)), "deg/m")
            print(f"     {name:6s}: |X|/A = {mag:6.3f} {unit}   phase = {np.degrees(np.angle(v)):7.1f} deg")


def run(cfg: Config, out_dir) -> BemResult:
    cpt.set_logging(logging.WARNING)
    body, mp = build_body(cfg)
    print_body_summary(cfg, body, mp)

    res = solve(cfg, body)
    print_rao_at_design_wave(cfg, res)

    cpt.export_dataset(out_dir / "hydro.nc", res.dataset, format="netcdf")
    res.rao_table().save(out_dir / "rao.npz")
    mp.save(out_dir / "ship_mass_properties.npz")
    return res
