"""Regular wave and the prescribed ship motion it induces (linear, from the RAO).

Capytaine time convention: xi_j(t) = Re{A * RAO_j * exp(-i w t)}, multiplied here by a
C2 smooth ramp r(t) so the simulation starts from rest without transients.
"""
from __future__ import annotations

import numpy as np


class RegularWave:
    def __init__(self, rao: np.ndarray, omega: float, beta: float, amplitude: float,
                 g: float, ramp_periods: float = 2.0):
        self.omega = omega
        self.beta = beta
        self.amplitude = amplitude
        self.k = omega**2 / g                       # deep water
        self.X = amplitude * np.asarray(rao)       # complex motion amplitudes (6,)
        self.t_ramp = ramp_periods * 2 * np.pi / omega

    @property
    def period(self) -> float:
        return 2 * np.pi / self.omega

    def _ramp(self, t: float) -> tuple[float, float, float]:
        """Smootherstep r(t) and its first two time derivatives."""
        s = t / self.t_ramp
        if s <= 0.0:
            return 0.0, 0.0, 0.0
        if s >= 1.0:
            return 1.0, 0.0, 0.0
        r = s**3 * (10 - 15 * s + 6 * s**2)
        dr = 30 * s**2 * (1 - s) ** 2 / self.t_ramp
        ddr = 60 * s * (1 - s) * (1 - 2 * s) / self.t_ramp**2
        return r, dr, ddr

    def ship_motion(self, t: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Ship generalized position, velocity and acceleration (6,) at time t."""
        r, dr, ddr = self._ramp(t)
        z = self.X * np.exp(-1j * self.omega * t)
        dz = -1j * self.omega * z
        ddz = -self.omega**2 * z
        return (np.real(r * z),
                np.real(dr * z + r * dz),
                np.real(ddr * z + 2 * dr * dz + r * ddz))

    def elevation(self, x, y, t: float):
        """Incident free-surface elevation eta(x, y, t)."""
        r, _, _ = self._ramp(t)
        phase = self.k * (x * np.cos(self.beta) + y * np.sin(self.beta)) - self.omega * t
        return r * self.amplitude * np.cos(phase)
