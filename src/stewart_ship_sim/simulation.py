"""Time-domain MuJoCo simulation: ship driven along its RAO motion, locked Stewart on deck."""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import mujoco
import numpy as np

from .config import Config
from .mass import ShipMassProperties
from .scene import HIDDEN_GEOM_GROUPS, LEG_SLIDE_LOCKS, SHIP_JOINTS, SeaSurface, build_scene_xml
from .waves import RegularWave


def quat_to_euler(q: np.ndarray) -> np.ndarray:
    """Quaternion (w, x, y, z) -> roll, pitch, yaw [rad], ZYX convention."""
    w, x, y, z = q
    return np.array([
        np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)),
        np.arcsin(np.clip(2 * (w * y - z * x), -1, 1)),
        np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)),
    ])


@dataclass
class TimeSeries:
    channels: dict[str, list] = field(default_factory=dict)

    def append(self, **values) -> None:
        for k, v in values.items():
            self.channels.setdefault(k, []).append(np.copy(v))

    def to_arrays(self) -> dict[str, np.ndarray]:
        return {k: np.array(v) for k, v in self.channels.items()}


class ShipStewartSim:
    def __init__(self, cfg: Config, mp: ShipMassProperties, wave: RegularWave,
                 sea: SeaSurface | None = None, wn: float = 40.0, zeta: float = 1.0):
        self.cfg = cfg
        self.wave = wave
        self.sea = sea or SeaSurface()
        self.wn, self.zeta = wn, zeta    # tracking controller bandwidth / damping

        self.xml = build_scene_xml(cfg, mp, self.sea)
        self.model = mujoco.MjModel.from_xml_string(self.xml)
        self.data = mujoco.MjData(self.model)
        m = self.model

        joint_ids = [m.joint(n).id for n in SHIP_JOINTS]
        self.ship_dofs = m.jnt_dofadr[joint_ids]
        self.ship_qadr = m.jnt_qposadr[joint_ids]
        self.leg_eq_ids = [m.equality(n).id for n in LEG_SLIDE_LOCKS]
        self.hfield_id = m.hfield("waves").id
        self._mass = np.zeros((m.nv, m.nv))
        self._sea_grid = self.sea.grid()

        self.upper_pos0 = np.zeros(3)
        self.upper_rel0 = np.zeros(3)

    @property
    def time(self) -> float:
        return self.data.time

    # --- control -----------------------------------------------------------
    def _apply_control(self, t: float) -> None:
        """Computed-torque tracking of the prescribed ship motion: M (qdd_des + PD) + bias."""
        m, d = self.model, self.data
        q_des, qd_des, qdd_des = self.wave.ship_motion(t)
        mujoco.mj_fullM(m, d, self._mass)
        M_ss = self._mass[np.ix_(self.ship_dofs, self.ship_dofs)]
        e = q_des - d.qpos[self.ship_qadr]
        ed = qd_des - d.qvel[self.ship_dofs]
        a = qdd_des + 2 * self.zeta * self.wn * ed + self.wn**2 * e
        d.qfrc_applied[:] = 0
        d.qfrc_applied[self.ship_dofs] = M_ss @ a + d.qfrc_bias[self.ship_dofs]

    def step(self, n: int = 1, hold_time: float | None = None) -> None:
        """Advance n steps, tracking the motion at the current time (or frozen at hold_time)."""
        for _ in range(n):
            self._apply_control(self.data.time if hold_time is None else hold_time)
            mujoco.mj_step(self.model, self.data)

    def settle(self, n_steps: int = 500) -> None:
        """Let the equality constraints settle with the ship at rest, then reset the clock."""
        self.step(n_steps, hold_time=0.0)
        self.data.time = 0.0
        mujoco.mj_forward(self.model, self.data)
        self.upper_pos0 = self.data.sensor("upper_pos").data.copy()
        self.upper_rel0 = self.data.sensor("upper_pos_rel").data.copy()

    # --- measurements ------------------------------------------------------
    def leg_forces(self) -> np.ndarray:
        """Constraint force on each locked prismatic leg joint [N] (positive: extending)."""
        d = self.data
        is_eq = d.efc_type == mujoco.mjtConstraint.mjCNSTR_EQUALITY
        forces = np.full(len(self.leg_eq_ids), np.nan)
        for i, eq_id in enumerate(self.leg_eq_ids):
            rows = is_eq & (d.efc_id == eq_id)
            if rows.any():
                forces[i] = d.efc_force[rows].sum()
        return forces

    def sample(self) -> dict[str, np.ndarray]:
        d, s = self.data, self.data.sensor
        g = self.cfg.env.g
        stewart = self.cfg.ship.stewart_pos
        return dict(
            t=d.time,
            ship_q=d.qpos[self.ship_qadr],
            ship_q_des=self.wave.ship_motion(d.time)[0],
            upper_pos=s("upper_pos").data - self.upper_pos0,
            upper_euler=quat_to_euler(s("upper_quat").data),
            # framelinacc includes -g like an accelerometer: remove it to get kinematic acceleration
            upper_acc=s("upper_linacc").data - np.array([0.0, 0.0, g]),
            upper_rel=s("upper_pos_rel").data - self.upper_rel0,
            leg_force=self.leg_forces(),
            eta_stewart=self.wave.elevation(stewart[0], stewart[1], d.time),
        )

    def sea_heights(self) -> np.ndarray:
        gx, gy = self._sea_grid
        return self.sea.normalize(self.wave.elevation(gx, gy, self.data.time), self.wave.amplitude)

    def update_sea(self) -> None:
        m = self.model
        adr = m.hfield_adr[self.hfield_id]
        m.hfield_data[adr:adr + self.sea.nrow * self.sea.ncol] = self.sea_heights()

    # --- drivers -----------------------------------------------------------
    def run(self, duration: float, record_every: int = 5, recorder=None, fps: int = 30) -> dict[str, np.ndarray]:
        """Simulate for `duration` seconds; optionally render frames into `recorder`."""
        steps_per_frame = round(1.0 / (fps * self.model.opt.timestep))
        log = TimeSeries()
        for step in range(int(duration / self.model.opt.timestep)):
            self.step()
            if step % record_every == 0:
                log.append(**self.sample())
            if recorder is not None and step % steps_per_frame == 0:
                self.update_sea()
                recorder.capture(self.data, self.hfield_id)
        return log.to_arrays()

    def view(self, fps: int = 30) -> None:
        import mujoco.viewer

        steps_per_frame = round(1.0 / (fps * self.model.opt.timestep))
        with mujoco.viewer.launch_passive(self.model, self.data) as v:
            v.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
            v.cam.fixedcamid = self.model.camera("world").id
            for g in HIDDEN_GEOM_GROUPS:
                v.opt.geomgroup[g] = 0
            while v.is_running():
                t0 = time.time()
                self.step(steps_per_frame)
                self.update_sea()
                v.update_hfield(self.hfield_id)
                v.sync()
                time.sleep(max(0.0, 1 / fps - (time.time() - t0)))
