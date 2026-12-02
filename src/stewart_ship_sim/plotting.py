"""Figures: RAO curves, time histories, leg forces."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .config import DOF_NAMES, Config
from .rao import RaoTable

DIRECTION_LABELS = {180.0: "180° (head sea)", 135.0: "135° (bow quartering)", 90.0: "90° (beam sea)"}


def plot_rao(cfg: Config, table: RaoTable, path: Path) -> None:
    wavelength_ratio = 2 * np.pi * cfg.env.g / table.omega**2 / cfg.ship.length
    fig, axs = plt.subplots(2, 3, figsize=(14, 7), sharex=True)
    for k, ax in enumerate(axs.flat):
        for beta in cfg.wave.directions_deg:
            ib = np.argmin(np.abs(table.wave_direction - np.deg2rad(beta)))
            mag = np.abs(table.rao[:, ib, k])
            ax.plot(wavelength_ratio, mag if k < 3 else np.degrees(mag), lw=1.8,
                    label=DIRECTION_LABELS.get(beta, f"{beta:.0f}°"))
        ax.axvline(cfg.wave.wavelength / cfg.ship.length, color="k", ls="--", lw=1)
        ax.set_title(DOF_NAMES[k])
        ax.set_ylabel("m/m" if k < 3 else "°/m")
        ax.set_xscale("log")
        ax.grid(alpha=0.3, which="both")
    for ax in axs[1]:
        ax.set_xlabel("λ / L")
    axs[0, 0].legend()
    fig.suptitle(f"RAO, L = {cfg.ship.length} m ship (Capytaine) — dashed: design wave")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_motion(cfg: Config, log: dict[str, np.ndarray], beta_deg: float, path: Path) -> None:
    t = log["t"]
    fig, axs = plt.subplots(4, 1, figsize=(12, 13), sharex=True)

    ax = axs[0]
    ax.plot(t, log["eta_stewart"], "k--", lw=1, label="incident η at Stewart [m]")
    for k in range(3):
        ax.plot(t, log["ship_q"][:, k], f"C{k}", label=f"ship {DOF_NAMES[k]} [m]")
    ax_r = ax.twinx()
    for k in range(3, 6):
        ax_r.plot(t, np.degrees(log["ship_q"][:, k]), f"C{k}", ls=":", lw=1.8, label=f"ship {DOF_NAMES[k]} [°]")
    ax.set_ylabel("[m]")
    ax_r.set_ylabel("angle [°]")
    handles = [h for a in (ax, ax_r) for h in a.get_legend_handles_labels()[0]]
    ax.legend(handles, [h.get_label() for h in handles], ncol=4, fontsize=8, loc="upper left")
    ax.set_title(f"Ship motion (Capytaine RAO) — {beta_deg:.0f}° waves, "
                 f"λ = {cfg.wave.wavelength} m, A = {cfg.wave.amplitude} m")

    rows = [
        ("upper_pos", ("x", "y", "z"), 1.0, "displacement [m]",
         "Stewart upper platform (locked joints) — inertial-frame motion"),
        ("upper_euler", ("roll", "pitch", "yaw"), np.degrees(1.0), "angle [°]", None),
        ("upper_acc", ("ax", "ay", "az"), 1.0 / cfg.env.g, "acceleration [g]", None),
    ]
    for ax, (key, names, scale, ylabel, title) in zip(axs[1:], rows):
        for k, name in enumerate(names):
            ax.plot(t, log[key][:, k] * scale, label=f"upper platform: {name}")
        ax.set_ylabel(ylabel)
        ax.legend(fontsize=8)
        if title:
            ax.set_title(title)
    axs[-1].set_xlabel("t [s]")
    for ax in axs:
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_leg_forces(log: dict[str, np.ndarray], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(12, 4))
    for i in range(log["leg_force"].shape[1]):
        ax.plot(log["t"], log["leg_force"][:, i], label=f"leg {i + 1}")
    ax.set_xlabel("t [s]")
    ax.set_ylabel("axial leg force [N]")
    ax.set_title("Holding force in the locked legs (positive: extending)")
    ax.grid(alpha=0.3)
    ax.legend(ncol=6, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
