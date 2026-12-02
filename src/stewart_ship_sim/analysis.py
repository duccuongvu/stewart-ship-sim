"""Steady-state amplitudes of the simulated response and a linear rigid-body cross-check."""
from __future__ import annotations

import numpy as np

from .config import DOF_NAMES, Config
from .waves import RegularWave


def steady_amplitude(log: dict[str, np.ndarray], key: str, period: float, n_periods: float = 2.0) -> np.ndarray:
    """Half peak-to-peak over the last n periods."""
    t = log["t"]
    window = t > t[-1] - n_periods * period
    x = log[key][window]
    return 0.5 * (x.max(axis=0) - x.min(axis=0))


def steady_mean(log: dict[str, np.ndarray], key: str, period: float, n_periods: float = 2.0) -> np.ndarray:
    t = log["t"]
    return log[key][t > t[-1] - n_periods * period].mean(axis=0)


def linear_point_motion(wave: RegularWave, cog: np.ndarray, point: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Complex displacement amplitude u = xi + theta x (P - G) and acceleration magnitude."""
    u = wave.X[:3] + np.cross(wave.X[3:], point - cog)
    return u, wave.omega**2 * np.abs(u)


def print_summary(cfg: Config, log: dict[str, np.ndarray], wave: RegularWave,
                  cog: np.ndarray, upper_rest: np.ndarray, beta_deg: float) -> None:
    T, g = wave.period, cfg.env.g

    def amp(key):
        return steady_amplitude(log, key, T)

    u, a = linear_point_motion(wave, cog, upper_rest)
    u = np.abs(u)

    print(f"\n=== Wave direction {beta_deg:.0f} deg, lambda = {cfg.wave.wavelength} m, "
          f"A = {wave.amplitude} m, T = {T:.2f} s ===")
    print("Ship motion amplitude (at CoG):")
    ship = amp("ship_q")
    for k, name in enumerate(DOF_NAMES):
        print(f"   {name:6s}: {ship[k]:.4f} m" if k < 3 else f"   {name:6s}: {np.degrees(ship[k]):.3f} deg")

    pos, ang, acc = amp("upper_pos"), np.degrees(amp("upper_euler")), amp("upper_acc")
    print("Stewart upper platform amplitude (inertial frame):")
    print(f"   displacement x/y/z = {pos[0]:.4f} / {pos[1]:.4f} / {pos[2]:.4f} m"
          f"   (linear: {u[0]:.4f} / {u[1]:.4f} / {u[2]:.4f})")
    print(f"   roll/pitch/yaw     = {ang[0]:.3f} / {ang[1]:.3f} / {ang[2]:.3f} deg")
    print(f"   acceleration x/y/z = {acc[0]:.3f} / {acc[1]:.3f} / {acc[2]:.3f} m/s^2"
          f"   (= {acc[0] / g:.3f} / {acc[1] / g:.3f} / {acc[2] / g:.3f} g;"
          f" linear: {a[0]:.3f} / {a[1]:.3f} / {a[2]:.3f})")
    print(f"   upper/base deflection from soft constraints = {1e3 * amp('upper_rel').max():.3f} mm")

    mean, dyn = steady_mean(log, "leg_force", T), amp("leg_force")
    print("Holding force in the 6 locked legs [N]: static mean +/- dynamic amplitude")
    for i in range(len(mean)):
        print(f"   leg {i + 1}: {mean[i]:8.1f} +/- {dyn[i]:6.1f}")
