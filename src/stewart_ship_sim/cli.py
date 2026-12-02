"""Command line entry point.

    stewart-ship-sim bem                      # Capytaine BEM + RAO
    stewart-ship-sim sim [--beta 90] [...]    # MuJoCo time-domain simulation
"""
from __future__ import annotations

import argparse
import dataclasses
import os

import numpy as np

from .config import DEFAULT, Config
from .paths import results_dir


def cmd_bem(cfg: Config, args: argparse.Namespace) -> None:
    from . import bem
    from .plotting import plot_rao

    out = results_dir()
    res = bem.run(cfg, out)
    plot_rao(cfg, res.rao_table(), out / "rao.png")
    print(f"\nSaved results to {out}")


def cmd_sim(cfg: Config, args: argparse.Namespace) -> None:
    os.environ.setdefault("MUJOCO_GL", "egl")  # headless rendering; must precede the mujoco import
    from .analysis import print_summary
    from .hull import closed_hull, write_stl
    from .mass import ShipMassProperties
    from .rao import RaoTable
    from .simulation import ShipStewartSim
    from .waves import RegularWave

    out = results_dir()
    try:
        table = RaoTable.load(out / "rao.npz")
        mp = ShipMassProperties.load(out / "ship_mass_properties.npz")
    except FileNotFoundError:
        raise SystemExit("Missing BEM results: run `stewart-ship-sim bem` first.")

    rao, omega, beta = table.nearest(cfg.wave_omega, args.beta)
    wave = RegularWave(rao, omega, beta, cfg.wave.amplitude, cfg.env.g)
    sim = ShipStewartSim(cfg, mp, wave)
    (out / "ship_stewart.xml").write_text(sim.xml)
    write_stl(out / "hull.stl", closed_hull(cfg.ship))

    sim.settle()
    if args.view:
        sim.view()
        return

    tag = f"beta{args.beta:g}"
    recorder = None
    if not args.no_video:
        from .rendering import CAMERAS, VideoRecorder
        try:
            recorder = VideoRecorder(sim.model, {c: out / f"ship_stewart_{tag}_{c}.mp4" for c in CAMERAS})
        except Exception as ex:  # noqa: BLE001  -- no GPU / EGL available
            print(f"Cannot create renderer, skipping video: {ex}")

    try:
        log = sim.run(args.duration, recorder=recorder)
    finally:
        if recorder is not None:
            recorder.close()

    np.savez(out / f"timeseries_{tag}.npz", **log)
    print_summary(cfg, log, wave, mp.com, sim.upper_pos0, args.beta)

    from .plotting import plot_leg_forces, plot_motion
    plot_motion(cfg, log, args.beta, out / f"motion_{tag}.png")
    plot_leg_forces(log, out / f"leg_forces_{tag}.png")
    print(f"\nSaved results to {out}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="stewart-ship-sim", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--amplitude", type=float, default=DEFAULT.wave.amplitude, help="wave amplitude [m]")
    parser.add_argument("--wavelength", type=float, default=DEFAULT.wave.wavelength, help="wavelength [m]")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("bem", help="solve the frequency-domain problem and compute RAOs").set_defaults(func=cmd_bem)

    p = sub.add_parser("sim", help="run the MuJoCo time-domain simulation")
    p.add_argument("--beta", type=float, default=180.0, help="wave direction [deg] (180 = head sea)")
    p.add_argument("--duration", type=float, default=30.0, help="simulated time [s]")
    p.add_argument("--view", action="store_true", help="open the interactive viewer")
    p.add_argument("--no-video", action="store_true", help="skip MP4 rendering")
    p.set_defaults(func=cmd_sim)

    args = parser.parse_args(argv)
    cfg = dataclasses.replace(
        DEFAULT, wave=dataclasses.replace(DEFAULT.wave, amplitude=args.amplitude, wavelength=args.wavelength))
    args.func(cfg, args)


if __name__ == "__main__":
    main()
