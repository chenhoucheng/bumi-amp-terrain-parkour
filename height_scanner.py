"""Wide-FOV Yaw-aligned Local Height Scanner & Foot Foothold Sampler for Noetix Bumi (v10).

Provides:
- 13 x 5 = 65 point yaw-aligned local elevation scanner covering:
    x in [-0.25, +0.95] m (1.20 m longitudinal, 10 cm resolution -> sees 3-4 stones ahead!)
    y in [-0.32, +0.32] m (0.64 m lateral, 16 cm resolution)
- Fast vectorized analytical height scanning (`scan_analytical`) using `TerrainMap`
- Exact MuJoCo `mj_ray` height scanning (`scan_raycast`) on terrain geomgroup=2
- BeamDojo / RPL-style 15-point foot-sole foothold overhang sampler (`sample_foot_overhang`)
"""
from __future__ import annotations

import mujoco
import numpy as np

from bumi_sim.terrain_parkour.terrain_builder import BUMI_FOOT_LENGTH, BUMI_FOOT_WIDTH, TerrainMap


class HeightScanner:
    """13 x 5 = 65 point yaw-aligned local elevation scanner around the robot base."""

    def __init__(
        self,
        x_range: tuple[float, float] = (-0.25, 0.95),
        y_range: tuple[float, float] = (-0.32, 0.32),
        nx: int = 13,
        ny: int = 5,
        clip_min: float = -0.40,
        clip_max: float = 1.00,
    ):
        self.nx = nx
        self.ny = ny
        self.num_points = nx * ny
        self.clip_min = clip_min
        self.clip_max = clip_max

        xs = np.linspace(x_range[0], x_range[1], nx, dtype=np.float64)
        ys = np.linspace(y_range[0], y_range[1], ny, dtype=np.float64)
        gx, gy = np.meshgrid(xs, ys, indexing="ij")  # shape (nx, ny), row-major x then y
        self.local_xy = np.stack([gx.reshape(-1), gy.reshape(-1)], axis=-1)  # (65, 2)

        # Full 19.5 cm foot-sole 5 x 3 sampling grid (heel -0.070 m to toe +0.125 m)
        fxs = np.linspace(-0.070, 0.125, 5, dtype=np.float64)
        fys = np.linspace(-0.5 * BUMI_FOOT_WIDTH + 0.004, 0.5 * BUMI_FOOT_WIDTH - 0.004, 3, dtype=np.float64)
        fgx, fgy = np.meshgrid(fxs, fys, indexing="ij")
        self.foot_local_xy = np.stack([fgx.reshape(-1), fgy.reshape(-1)], axis=-1)  # (15, 2)

    def get_world_points(self, base_xy: np.ndarray, yaw: float) -> np.ndarray:
        """Transform local scan grid into world XY coordinates."""
        cy, sy = np.cos(yaw), np.sin(yaw)
        lx = self.local_xy[:, 0]
        ly = self.local_xy[:, 1]
        wx = base_xy[0] + cy * lx - sy * ly
        wy = base_xy[1] + sy * lx + cy * ly
        return np.stack([wx, wy], axis=-1)

    def scan_analytical(
        self,
        tmap: TerrainMap,
        base_pos: np.ndarray,
        yaw: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (rel_heights[N], world_z[N], world_xy[N, 2]).

        rel_heights = clip(base_z - terrain_z, clip_min, clip_max), matching RPL / legged_gym convention.
        """
        wxy = self.get_world_points(base_pos[:2], yaw)
        wz = tmap.query_height(wxy[:, 0], wxy[:, 1])
        rel = np.clip(float(base_pos[2]) - wz, self.clip_min, self.clip_max).astype(np.float32)
        return rel, wz, wxy

    def scan_raycast(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        base_pos: np.ndarray,
        yaw: float,
        ray_start_z: float = 3.0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Reference MuJoCo `mj_ray` height scan against terrain geomgroup=2 only."""
        wxy = self.get_world_points(base_pos[:2], yaw)
        wz = np.zeros(self.num_points, dtype=np.float64)
        geomgroup = np.array([0, 0, 1, 0, 0, 0], dtype=np.uint8)
        pnt = np.zeros(3, dtype=np.float64)
        vec = np.array([0.0, 0.0, -1.0], dtype=np.float64)
        geomid = np.zeros(1, dtype=np.int32)

        for i in range(self.num_points):
            pnt[0] = wxy[i, 0]
            pnt[1] = wxy[i, 1]
            pnt[2] = ray_start_z
            dist = mujoco.mj_ray(model, data, pnt, vec, geomgroup, 1, -1, geomid)
            if dist >= 0.0:
                wz[i] = ray_start_z - dist
            else:
                wz[i] = 0.0

        rel = np.clip(float(base_pos[2]) - wz, self.clip_min, self.clip_max).astype(np.float32)
        return rel, wz, wxy

    def sample_foot_overhang(
        self,
        tmap: TerrainMap,
        foot_pos: np.ndarray,
        foot_yaw: float,
        drop_threshold: float = 0.025,
    ) -> float:
        """Return fraction [0, 1] of 15 foot-sole points overhanging a drop > 2.5 cm."""
        cy, sy = np.cos(foot_yaw), np.sin(foot_yaw)
        lx = self.foot_local_xy[:, 0]
        ly = self.foot_local_xy[:, 1]
        wx = foot_pos[0] + cy * lx - sy * ly
        wy = foot_pos[1] + sy * lx + cy * ly
        wz = tmap.query_height(wx, wy)
        sole_z = float(foot_pos[2]) - 0.04
        overhang = (sole_z - wz) > drop_threshold
        return float(np.mean(overhang))
