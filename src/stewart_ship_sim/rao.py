"""Response amplitude operator table (Capytaine output, consumed by the time-domain sim)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class RaoTable:
    rao: np.ndarray             # complex, shape (n_omega, n_direction, 6), per unit wave amplitude
    omega: np.ndarray           # [rad/s]
    wave_direction: np.ndarray  # [rad], Capytaine convention

    def save(self, path: Path) -> None:
        np.savez(path, rao=self.rao, omega=self.omega, wave_direction=self.wave_direction)

    @classmethod
    def load(cls, path: Path) -> RaoTable:
        data = np.load(path)
        return cls(data["rao"], data["omega"], data["wave_direction"])

    def nearest(self, omega: float, beta_deg: float) -> tuple[np.ndarray, float, float]:
        """RAO vector at the nearest tabulated (omega, direction): (rao, omega, beta_rad)."""
        iw = np.argmin(np.abs(self.omega - omega))
        ib = np.argmin(np.abs(self.wave_direction - np.deg2rad(beta_deg)))
        return self.rao[iw, ib], float(self.omega[iw]), float(self.wave_direction[ib])
