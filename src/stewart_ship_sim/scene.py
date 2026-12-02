"""MJCF scene: driven ship body, Stewart platform on deck (all leg joints locked), sea surface.

The ship has 6 joints (3 slides + 3 hinges about the combined CoG) and is driven along
the RAO trajectory. The original Stewart model is spliced onto the deck; every leg joint
gets a rigid equality lock, so the platform behaves as a rigid body and the constraint
force on each prismatic joint is the force its actuator would have to hold.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass

import numpy as np

from .config import Config
from .hull import visual_parts
from .mass import ShipMassProperties
from .paths import STEWART_DIR, STEWART_XML

SHIP_JOINTS = ("ship_surge", "ship_sway", "ship_heave", "ship_roll", "ship_pitch", "ship_yaw")
N_LEGS = 6
LEG_SLIDE_LOCKS = tuple(f"lock_joint_lu_{i}" for i in range(1, N_LEGS + 1))
HIDDEN_GEOM_GROUPS = (3, 4)  # debug sites, not rendered

PART_MATERIALS = {
    "hull_bottom": "antifoul", "hull_side": "topside", "bulwark": "topside",
    "bulwark_in": "white", "bulwark_top": "white", "deck": "deck",
}

MATERIALS = """
    <material name="antifoul" rgba="0.62 0.12 0.1 1" specular="0.2" shininess="0.3"/>
    <material name="topside" rgba="0.08 0.14 0.26 1" specular="0.4" shininess="0.6"/>
    <material name="white" rgba="0.93 0.93 0.9 1" specular="0.3" shininess="0.5"/>
    <material name="deck" rgba="0.55 0.57 0.55 1" specular="0.1"/>
    <material name="steel" rgba="0.35 0.37 0.4 1" specular="0.5" shininess="0.7"/>
    <material name="glass" rgba="0.05 0.08 0.12 1" specular="0.9" shininess="1"/>
    <texture name="water_tex" type="2d" builtin="flat" rgb1="0.06 0.27 0.40" mark="random" random="0.08"
             markrgb="0.35 0.6 0.75" width="512" height="512"/>
    <material name="water_mat" texture="water_tex" texrepeat="30 20" rgba="1 1 1 0.88"
              specular="0.9" shininess="0.95"/>
    <texture type="skybox" builtin="gradient" rgb1="0.45 0.62 0.85" rgb2="0.72 0.80 0.88"
             width="512" height="3072"/>
"""

VISUAL = """
  <visual>
    <headlight diffuse="0.25 0.25 0.25" ambient="0.25 0.27 0.3" specular="0 0 0"/>
    <global azimuth="140" elevation="-15" offwidth="1920" offheight="1080" fovy="40"/>
    <quality shadowsize="8192" offsamples="8"/>
    <map znear="0.002" zfar="40" fogstart="2.0" fogend="7.0" shadowclip="1.2" haze="0.4"/>
    <rgba fog="0.72 0.80 0.88 1" haze="0.72 0.80 0.88 1"/>
  </visual>
"""

LIGHTS = """
    <light name="sun" pos="-40 -60 80" dir="0.4 0.6 -0.7" directional="true" castshadow="true"
           diffuse="0.85 0.82 0.75" specular="0.4 0.4 0.4"/>
    <light name="fill" pos="40 60 30" dir="-0.5 -0.6 -0.4" directional="true" castshadow="false"
           diffuse="0.25 0.28 0.32" specular="0 0 0"/>
"""

SENSORS = """
    <framepos    name="upper_pos"     objtype="site" objname="upper_center"/>
    <framequat   name="upper_quat"    objtype="site" objname="upper_center"/>
    <framelinacc name="upper_linacc"  objtype="site" objname="upper_center"/>
    <frameangvel name="upper_angvel"  objtype="site" objname="upper_center"/>
    <framepos    name="upper_pos_rel" objtype="site" objname="upper_center" reftype="site" refname="base_center"/>
    <framequat   name="upper_quat_rel" objtype="site" objname="upper_center" reftype="site" refname="base_center"/>
    <accelerometer name="upper_accel" site="upper_center"/>
"""


@dataclass(frozen=True)
class SeaSurface:
    """Height field used only for rendering the incident wave."""

    half_x: float = 160.0
    half_y: float = 110.0
    nrow: int = 221     # along y
    ncol: int = 321     # along x

    def grid(self) -> tuple[np.ndarray, np.ndarray]:
        return np.meshgrid(np.linspace(-self.half_x, self.half_x, self.ncol),
                           np.linspace(-self.half_y, self.half_y, self.nrow))

    @staticmethod
    def normalize(eta: np.ndarray, amplitude: float) -> np.ndarray:
        """Map eta in [-A, A] to hfield data in [0, 1]."""
        return np.clip((eta + amplitude) / (2 * amplitude), 0.0, 1.0).ravel()


def _fmt(v) -> str:
    return " ".join(f"{x:.8g}" for x in np.ravel(v))


def _mesh_asset(name: str, verts: np.ndarray, tris: np.ndarray) -> str:
    return f'<mesh name="{name}" vertex="{_fmt(verts)}" face="{" ".join(map(str, tris.ravel()))}" inertia="shell"/>'


@dataclass
class _StewartParts:
    default: str
    assets: str
    bodies: str
    equalities: str
    leg_joints: list[str]


def _load_stewart() -> _StewartParts:
    root = ET.parse(STEWART_XML).getroot()
    world = root.find("worldbody")

    # A freejoint is only allowed on top-level bodies: replace the upper plate's
    # freejoint by 3 slides + 1 ball. The plate stays held by the original welds.
    upper = world.find("./body[@name='upper']")
    upper.remove(upper.find("freejoint"))
    for i, axis in enumerate(("1 0 0", "0 1 0", "0 0 1")):
        upper.insert(i, ET.Element("joint", name=f"upper_t{i}", type="slide", axis=axis))
    upper.insert(3, ET.Element("joint", name="upper_rot", type="ball"))

    def dump(elements) -> str:
        return "\n".join(ET.tostring(e, encoding="unicode") for e in elements)

    return _StewartParts(
        default=ET.tostring(root.find("default"), encoding="unicode"),
        assets=dump(root.find("asset")),
        bodies=dump(world),
        equalities=dump(root.find("equality")),
        leg_joints=[j.get("name") for j in world.iter("joint") if not j.get("name").startswith("upper_")],
    )


def _ship_visual_geoms(cfg: Config, com: np.ndarray) -> tuple[str, str]:
    """Hull meshes + simple superstructure, in the ship body frame (origin at CoG)."""
    parts = visual_parts(cfg.ship)
    assets = "\n".join(_mesh_asset(name, v, t) for name, (v, t) in parts.items())
    geoms = [f'<geom type="mesh" mesh="{name}" pos="{_fmt(-com)}" material="{PART_MATERIALS[name]}" class="vis"/>'
             for name in parts]

    zd = cfg.ship.z_deck - com[2]
    xc = -9.0 - com[0]                      # wheelhouse, aft
    xs = cfg.ship.stewart_x - com[0]        # Stewart foundation
    # (type, size, (x, y, z), material)
    superstructure = [
        ("box", "2.6 2.4 1.2", (xc, 0, zd + 1.2), "white"),
        ("box", "1.9 2.0 0.75", (xc + 0.4, 0, zd + 3.15), "white"),
        ("box", "1.92 2.02 0.28", (xc + 0.4, 0, zd + 3.25), "glass"),
        ("box", "2.62 2.42 0.25", (xc, 0, zd + 1.6), "glass"),
        ("box", "2.1 2.2 0.06", (xc + 0.4, 0, zd + 3.93), "topside"),
        ("cylinder", "0.08 1.6", (xc, 0, zd + 5.5), "white"),
        ("box", "0.05 0.9 0.05", (xc, 0, zd + 6.3), "white"),
        ("box", "1.2 1.2 0.15", (xs, 0, zd - 0.13), "steel"),
    ]
    geoms += [f'<geom type="{t}" size="{size}" pos="{" ".join(f"{p:.4g}" for p in pos)}" '
              f'material="{mat}" class="vis"/>' for t, size, pos, mat in superstructure]
    return assets, "\n      ".join(geoms)


def build_scene_xml(cfg: Config, mp: ShipMassProperties, sea: SeaSurface) -> str:
    stewart = _load_stewart()
    com = mp.com
    amp = cfg.wave.amplitude
    stewart_pos = cfg.ship.stewart_pos
    inertia_ship = np.diag(mp.inertia_ship)
    hull_assets, hull_geoms = _ship_visual_geoms(cfg, com)
    locks = "\n    ".join(f'<joint name="lock_{j}" joint1="{j}" polycoef="0 0 0 0 0" solref="0.002 1"/>'
                          for j in stewart.leg_joints)
    onboard_cam = stewart_pos - com + np.array([-4.0, -3.5, 2.2])
    close_cam = stewart_pos + np.array([3.0, -6.0, 4.0])

    return f"""
<mujoco model="ship_stewart">
  <compiler angle="radian" meshdir="{STEWART_DIR / 'assets'}" autolimits="true" inertiafromgeom="true"/>
  <option timestep="0.002" integrator="implicitfast"/>
  <size memory="50M"/>
  <statistic center="{_fmt(stewart_pos)}" extent="30"/>
  {VISUAL}
  {stewart.default}
  <default>
    <default class="vis">
      <geom contype="0" conaffinity="0" density="0" group="1"/>
    </default>
  </default>

  <asset>
    {stewart.assets}
    {hull_assets}
    {MATERIALS}
    <hfield name="waves" nrow="{sea.nrow}" ncol="{sea.ncol}" size="{sea.half_x} {sea.half_y} {2 * amp:.6g} 0.05"/>
  </asset>

  <worldbody>
    {LIGHTS}
    <geom name="sea" type="hfield" hfield="waves" pos="0 0 {-amp:.6g}" material="water_mat"
          contype="0" conaffinity="0"/>

    <body name="ship" pos="{_fmt(com)}">
      <joint name="ship_surge" type="slide" axis="1 0 0"/>
      <joint name="ship_sway"  type="slide" axis="0 1 0"/>
      <joint name="ship_heave" type="slide" axis="0 0 1"/>
      <joint name="ship_roll"  type="hinge" axis="1 0 0"/>
      <joint name="ship_pitch" type="hinge" axis="0 1 0"/>
      <joint name="ship_yaw"   type="hinge" axis="0 0 1"/>
      <inertial pos="{_fmt(mp.com_ship - com)}" mass="{mp.m_ship:.8g}" diaginertia="{_fmt(inertia_ship)}"/>
      {hull_geoms}
      <site name="ship_cog" type="sphere" size="0.1" rgba="1 1 0 1" group="4"/>
      <camera name="onboard" mode="fixed" pos="{_fmt(onboard_cam)}" xyaxes="0.66 -0.75 0 0.28 0.25 0.93"/>
      <frame pos="{_fmt(stewart_pos - com)}">
        {stewart.bodies}
      </frame>
    </body>
    <camera name="world" mode="targetbody" target="ship" pos="22 -34 7"/>
    <camera name="close" mode="targetbody" target="upper" pos="{_fmt(close_cam)}"/>
  </worldbody>

  <equality>
    {stewart.equalities}
    {locks}
  </equality>

  <sensor>
    {SENSORS}
  </sensor>
</mujoco>
"""
