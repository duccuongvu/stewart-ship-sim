"""Rigid-body mass properties: locked Stewart platform and the combined ship."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .config import Config
from .paths import STEWART_XML


@dataclass
class RigidBody:
    mass: float
    com: np.ndarray       # centre of mass
    inertia: np.ndarray   # 3x3 inertia tensor about the centre of mass


def parallel_axis(inertia: np.ndarray, mass: float, r: np.ndarray) -> np.ndarray:
    """Shift an inertia tensor from the centre of mass by offset r."""
    return inertia + mass * (r @ r * np.eye(3) - np.outer(r, r))


def locked_stewart(xml_path: Path = STEWART_XML) -> RigidBody:
    """Stewart platform with every joint locked, at the reference pose (qpos0).

    Expressed in the base frame (origin = mounting point on deck).
    """
    import mujoco

    m = mujoco.MjModel.from_xml_path(str(xml_path))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)

    masses = m.body_mass[1:]          # skip world body
    total = masses.sum()
    com = (masses[:, None] * d.xipos[1:]).sum(axis=0) / total
    inertia = np.zeros((3, 3))
    for b in range(1, m.nbody):
        R = d.ximat[b].reshape(3, 3)
        inertia += parallel_axis(R @ np.diag(m.body_inertia[b]) @ R.T, m.body_mass[b], d.xipos[b] - com)
    return RigidBody(float(total), com, inertia)


@dataclass
class ShipMassProperties:
    """Hull + locked Stewart, in hydrostatic equilibrium with zero trim."""

    m_total: float
    m_ship: float
    m_stewart: float
    com: np.ndarray           # combined centre of gravity (RAO rotation centre)
    com_ship: np.ndarray
    com_stewart: np.ndarray
    inertia_ship: np.ndarray  # about com_ship
    inertia_total: np.ndarray  # about com
    volume: float
    cob: np.ndarray

    @property
    def mass_matrix(self) -> np.ndarray:
        M = np.zeros((6, 6))
        M[:3, :3] = self.m_total * np.eye(3)
        M[3:, 3:] = self.inertia_total
        return M

    def save(self, path: Path) -> None:
        np.savez(path, **{k: np.asarray(v) for k, v in asdict(self).items()})

    @classmethod
    def load(cls, path: Path) -> ShipMassProperties:
        data = np.load(path)
        fields = cls.__dataclass_fields__
        return cls(**{k: (data[k].item() if data[k].ndim == 0 else data[k]) for k in fields})


def ship_mass_properties(cfg: Config, volume: float, cob: np.ndarray,
                         stewart: RigidBody) -> ShipMassProperties:
    """Total mass = displacement; hull LCG/TCG chosen so the combined CoG sits above the CoB."""
    ship = cfg.ship
    m_total = cfg.env.rho * volume
    com_stewart = ship.stewart_pos + stewart.com
    m_ship = m_total - stewart.mass

    xy_ship = (m_total * cob[:2] - stewart.mass * com_stewart[:2]) / m_ship
    com_ship = np.array([*xy_ship, ship.zg])
    inertia_ship = m_ship * np.diag(ship.radii_of_gyration**2)

    com = (m_ship * com_ship + stewart.mass * com_stewart) / m_total
    inertia_total = (parallel_axis(inertia_ship, m_ship, com_ship - com)
                     + parallel_axis(stewart.inertia, stewart.mass, com_stewart - com))

    return ShipMassProperties(
        m_total=m_total, m_ship=m_ship, m_stewart=stewart.mass,
        com=com, com_ship=com_ship, com_stewart=com_stewart,
        inertia_ship=inertia_ship, inertia_total=inertia_total,
        volume=volume, cob=np.asarray(cob),
    )
