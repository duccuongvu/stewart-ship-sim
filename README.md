# stewart-ship-sim

A 30 m ship with a Stewart platform mounted on its deck, in regular waves.

- **Capytaine** solves the linear frequency-domain problem (radiation + diffraction) and gives the 6-DOF RAOs.
- **MuJoCo** drives the ship along that RAO motion in the time domain, with the Stewart platform on deck and
  every leg joint locked. It records how the upper platform moves and accelerates, and the holding force in each leg.

## Setup

The Stewart platform model is the git submodule
[`third_party/stewart_platform_mujoco`](https://github.com/duccuongvu/stewart_platform_mujoco), so clone recursively:

```bash
git clone --recursive <repo-url> stewart-ship-sim
cd stewart-ship-sim
# already cloned without it?
git submodule update --init --recursive

uv venv .venv && uv pip install --python .venv/bin/python -e .
```

## Usage

```bash
stewart-ship-sim bem                    # BEM + RAO           -> results/rao.png, rao.npz, hydro.nc
stewart-ship-sim sim                    # head sea (180°)     -> results/motion_*.png, leg_forces_*.png, *.mp4
stewart-ship-sim sim --beta 90          # beam sea
stewart-ship-sim sim --no-video         # plots only (no MP4 rendering)
stewart-ship-sim sim --view             # interactive viewer
stewart-ship-sim --amplitude 1.0 sim    # global wave options go before the subcommand
```

Run `bem` before `sim`: the simulation reads `results/rao.npz` and `results/ship_mass_properties.npz`.
Video rendering runs headless through EGL (`MUJOCO_GL=egl` by default).
`python -m stewart_ship_sim ...` does the same as the `stewart-ship-sim` command.

## Layout

```
src/stewart_ship_sim/
  config.py      Parameters (environment, ship, wave) as frozen dataclasses
  paths.py       Repository paths (results/, submodule)
  hull.py        Parametric hull form and its meshes (BEM, rendering, STL)
  mass.py        Locked Stewart rigid-body properties, combined ship mass properties
  bem.py         Capytaine model, solve, viscous roll damping, RAO report
  rao.py         RAO table I/O
  waves.py       Regular wave + prescribed ship motion (smooth ramp-in)
  scene.py       MJCF generation: ship, spliced Stewart model, sea surface, cameras
  simulation.py  MuJoCo loop, computed-torque tracking, sensors, leg forces, viewer
  rendering.py   Offscreen multi-camera MP4 recording
  analysis.py    Steady-state amplitudes and a linear rigid-body cross-check
  plotting.py    RAO, motion and leg-force figures
  cli.py         Command line entry point
third_party/stewart_platform_mujoco/   Stewart platform MJCF + meshes (submodule)
results/                               Outputs; only the PNG figures are tracked
```

## Model

| | |
|---|---|
| Hull | L × B × T × D = 30 × 8 × 2 × 4 m, parametric form; displacement ≈ 359 t, GM_T ≈ 1.28 m |
| Stewart | 131 kg, base mounted 8 m forward of midship on the deck centreline |
| Design wave | λ = L = 30 m (ω = 1.433 rad/s, T = 4.38 s), amplitude 0.5 m; directions 180°, 135°, 90° |
| BEM | 1560 panels, interior lid against irregular frequencies, extra roll damping at 5 % of critical |
| MuJoCo | 2 ms step; ship tracked with M(q̈_des + PD) + bias; leg joints locked by stiff equality constraints |

Coordinate system: origin on the calm-water plane at midship on the centreline; x towards the bow, y to port, z up.
The wave direction uses the Capytaine convention (0° = following sea, 180° = head sea).

## Results

| RAO | Motion (β = 180°) | Leg forces (β = 180°) |
|---|---|---|
| ![RAO](results/rao.png) | ![motion](results/motion_beta180.png) | ![leg forces](results/leg_forces_beta180.png) |

## Assumptions

Linear potential flow, zero forward speed, a single regular wave. The Stewart platform (131 kg) is lumped into the
ship's mass and inertia (359 t), so it has a negligible effect on the ship motion and is treated as one-way coupled.
