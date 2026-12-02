"""Offscreen multi-camera video recording."""
from __future__ import annotations

from pathlib import Path

import mujoco

from .scene import HIDDEN_GEOM_GROUPS

CAMERAS = ("world", "close", "onboard")


class VideoRecorder:
    """Renders each camera into its own MP4. Use as a context manager."""

    def __init__(self, model: mujoco.MjModel, out_paths: dict[str, Path], fps: int = 30,
                 width: int = 1920, height: int = 1080, crf: int = 24):
        import imageio.v2 as imageio

        self.model = model
        self.paths = out_paths
        self.renderer = mujoco.Renderer(model, height=height, width=width)
        self.options = mujoco.MjvOption()
        for g in HIDDEN_GEOM_GROUPS:
            self.options.geomgroup[g] = 0
        self.writers = {
            cam: imageio.get_writer(path, fps=fps, codec="libx264", quality=None, macro_block_size=8,
                                    ffmpeg_params=["-crf", str(crf), "-preset", "slow"])
            for cam, path in out_paths.items()
        }

    def capture(self, data: mujoco.MjData, hfield_id: int | None = None) -> None:
        if hfield_id is not None:
            mujoco.mjr_uploadHField(self.model, self.renderer._mjr_context, hfield_id)
        for cam, writer in self.writers.items():
            self.renderer.update_scene(data, camera=cam, scene_option=self.options)
            flags = self.renderer.scene.flags
            flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 1
            flags[mujoco.mjtRndFlag.mjRND_FOG] = 1
            flags[mujoco.mjtRndFlag.mjRND_SKYBOX] = 1
            flags[mujoco.mjtRndFlag.mjRND_HAZE] = 1
            flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0
            writer.append_data(self.renderer.render())

    def close(self) -> None:
        for writer in self.writers.values():
            writer.close()
        self.renderer.close()

    def __enter__(self) -> VideoRecorder:
        return self

    def __exit__(self, *exc) -> None:
        self.close()
