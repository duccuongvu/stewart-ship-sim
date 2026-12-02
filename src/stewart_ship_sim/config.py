"""Simulation parameters.

Coordinate system (shared by Capytaine and MuJoCo): origin on the calm-water
plane, at midship, on the centreline; x points to the bow, y to port, z up.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

DOF_NAMES = ("Surge", "Sway", "Heave", "Roll", "Pitch", "Yaw")


@dataclass(frozen=True)
class Environment:
    rho: float = 1025.0           # sea water density [kg/m^3]
    g: float = 9.81               # gravity [m/s^2]
    water_depth: float = np.inf   # deep water


@dataclass(frozen=True)
class Ship:
    length: float = 30.0
    beam: float = 8.0
    draft: float = 2.0
    depth: float = 4.0            # keel to deck
    zg: float = 0.3               # hull centre of gravity above the waterline (KG = draft + zg)
    roll_damping_ratio: float = 0.05  # viscous roll damping, fraction of critical
    stewart_x: float = 8.0        # Stewart base position on deck (forward of midship)
    stewart_y: float = 0.0

    @property
    def z_deck(self) -> float:
        return self.depth - self.draft

    @property
    def stewart_pos(self) -> np.ndarray:
        return np.array([self.stewart_x, self.stewart_y, self.z_deck])

    @property
    def radii_of_gyration(self) -> np.ndarray:
        """Empirical radii of gyration (kxx, kyy, kzz) for a small vessel."""
        return np.array([0.35 * self.beam, 0.25 * self.length, 0.26 * self.length])


@dataclass(frozen=True)
class Wave:
    wavelength: float = 30.0      # equal to the ship length
    amplitude: float = 0.5        # H = 1 m
    # Capytaine convention: 0 = propagating towards +x (following sea), 180 = head sea
    directions_deg: tuple[float, ...] = (180.0, 135.0, 90.0)

    @property
    def wavenumber(self) -> float:
        return 2 * np.pi / self.wavelength


@dataclass(frozen=True)
class Config:
    env: Environment = field(default_factory=Environment)
    ship: Ship = field(default_factory=Ship)
    wave: Wave = field(default_factory=Wave)
    omega_sweep: tuple[float, float, int] = (0.3, 2.6, 47)  # RAO frequency range (start, stop, n)

    @property
    def wave_omega(self) -> float:
        """Deep-water dispersion relation for the design wave."""
        return float(np.sqrt(self.env.g * self.wave.wavenumber))

    @property
    def wave_period(self) -> float:
        return 2 * np.pi / self.wave_omega

    def omegas(self) -> np.ndarray:
        """RAO sweep frequencies, including the design wave frequency."""
        return np.unique(np.append(np.linspace(*self.omega_sweep), self.wave_omega))


DEFAULT = Config()
