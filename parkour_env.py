"""Multi-Process MuJoCo Vectorized Environment for Noetix Bumi 21-DoF Terrain Parkour RL.

100% isolated from `bumi_sim/amp/` while staying binary-compatible with:
- Official 21-DoF PD gains, effort limits, action scales, and IsaacLab joint order
- Official 71-dim x 5-frame proprioception prefix (extended with 45-dim 9x5 height scan -> 400-dim policy obs)
- Official 116-dim x 4-frame AMP discriminator observation
- Warm-starting from `bumi_lateral_sota_v8_175.pt` (355->400 Actor, 80->135 Critic zero-init)
"""
from __future__ import annotations

import json
import multiprocessing as mp
import os
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from bumi_sim.terrain_parkour.height_scanner import HeightScanner
from bumi_sim.terrain_parkour.terrain_builder import (
    ASSETS_DIR,
    BUMI_STAND_BASE_Z,
    LaneSpec,
    ROOT,
    TerrainMap,
    generate_arena_xml,
)

# Reference AMP motions (read-only from official repo)
AMP_WALK_DIR = ROOT / "repos/noetix_bumi_lab/source/NoetixBumi/NoetixBumi/assets/datasets/amp_data/bumi/bumi_walkrandarm"
WALK_ONLY_MOTION_FILES = [
    str(AMP_WALK_DIR / "bumi_walkforward_from_policy.json"),
]
STAND_TO_WALK_MOTION_FILES = [
    str(AMP_WALK_DIR / "bumi_stand_to_walk_from_policy.json"),
    str(AMP_WALK_DIR / "bumi_walkforward_from_policy.json"),
]
DEFAULT_MOTION_FILES = [
    str(AMP_WALK_DIR / "bumi_stand_from_policy.json"),
    str(AMP_WALK_DIR / "bumi_stand_to_walk_from_policy.json"),
    str(AMP_WALK_DIR / "bumi_walkforward_from_policy.json"),
]

# Official IsaacLab / Policy joint order (21 DoF)
ISAACLAB_JOINT_NAMES = [
    "l_leg_pitch_joint",
    "r_leg_pitch_joint",
    "waist_yaw_joint",
    "l_leg_roll_joint",
    "r_leg_roll_joint",
    "l_arm_pitch_joint",
    "r_arm_pitch_joint",
    "l_leg_yaw_joint",
    "r_leg_yaw_joint",
    "l_arm_roll_joint",
    "r_arm_roll_joint",
    "l_knee_pitch_joint",
    "r_knee_pitch_joint",
    "l_arm_yaw_joint",
    "r_arm_yaw_joint",
    "l_ankle_pitch_joint",
    "r_ankle_pitch_joint",
    "l_elbow_pitch_joint",
    "r_elbow_pitch_joint",
    "l_ankle_roll_joint",
    "r_ankle_roll_joint",
]

OFFICIAL_DEFAULT_POS = {
    "l_leg_pitch_joint": -0.1495,
    "r_leg_pitch_joint": -0.1495,
    "l_knee_pitch_joint": 0.3215,
    "r_knee_pitch_joint": 0.3215,
    "l_ankle_pitch_joint": -0.1720,
    "r_ankle_pitch_joint": -0.1720,
    "l_arm_roll_joint": 0.3,
    "r_arm_roll_joint": -0.3,
}


def _joint_params(name: str) -> tuple[float, float, float]:
    """Return (kp, kd, effort_limit) matching official bumi.py."""
    if "leg_yaw" in name:
        return 60.0, 2.5, 27.0
    if "leg_roll" in name:
        return 60.0, 3.0, 27.0
    if "leg_pitch" in name:
        return 60.0, 3.0, 60.0
    if "knee_pitch" in name:
        return 45.0, 2.0, 60.0
    if "ankle_pitch" in name or "ankle_roll" in name:
        return 10.0, 0.5, 13.0
    if "waist_yaw" in name:
        return 53.0, 3.4, 27.0
    return 12.0, 0.4, 5.5


def _quat_to_euler_rp(qw: float, qx: float, qy: float, qz: float) -> tuple[float, float]:
    sinr_cosp = 2.0 * (qw * qx + qy * qz)
    cosr_cosp = 1.0 - 2.0 * (qx * qx + qy * qy)
    roll = float(np.arctan2(sinr_cosp, cosr_cosp))
    sinp = np.clip(2.0 * (qw * qy - qz * qx), -1.0, 1.0)
    pitch = float(np.arcsin(sinp))
    return roll, pitch


def _quat_to_yaw(q_wxyz: np.ndarray) -> float:
    w, x, y, z = float(q_wxyz[0]), float(q_wxyz[1]), float(q_wxyz[2]), float(q_wxyz[3])
    return float(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


def _wrap_angle(a: float) -> float:
    return float((a + np.pi) % (2.0 * np.pi) - np.pi)


def _quat_rotate_inverse(q_wxyz: np.ndarray, v: np.ndarray) -> np.ndarray:
    w, x, y, z = q_wxyz[0], q_wxyz[1], q_wxyz[2], q_wxyz[3]
    qvec = np.array([x, y, z], dtype=np.float64)
    a = v * (2.0 * w * w - 1.0)
    b = np.cross(qvec, v) * (2.0 * w)
    c = qvec * (2.0 * np.dot(qvec, v))
    return a - b + c


def _quat_rotate_yaw_inverse(q_wxyz: np.ndarray, v: np.ndarray) -> np.ndarray:
    yaw = _quat_to_yaw(q_wxyz)
    cy, sy = np.cos(-yaw), np.sin(-yaw)
    return np.array([cy * v[0] - sy * v[1], sy * v[0] + cy * v[1], v[2]], dtype=np.float64)


def _quat_apply(q_wxyz: np.ndarray, v: np.ndarray) -> np.ndarray:
    w, x, y, z = q_wxyz[0], q_wxyz[1], q_wxyz[2], q_wxyz[3]
    qvec = np.array([x, y, z], dtype=np.float64)
    t = 2.0 * np.cross(qvec, v)
    return v + w * t + np.cross(qvec, t)


# Stage-to-lane sampling presets (v13: 25% flat to cure -19deg flat backlean + 75% stepping stones)
STAGE_LANE_WEIGHTS: dict[str, dict[str, float]] = {
    "flat": {"flat": 1.0},
    "stones_virtual": {"flat": 0.20, "stones": 0.80},
    "stones_curriculum": {"flat": 0.25, "stones": 0.75},
    "stones_pad": {"flat": 0.20, "stones": 0.80},
    "stones": {"flat": 0.25, "stones": 0.75},
}


class SingleBumiParkourEnv:
    """One MuJoCo simulation instance for Noetix Bumi 21-DoF stepping-stones locomotion (v10)."""

    POLICY_OBS_FRAME_DIM = 71
    POLICY_HISTORY_LEN = 5
    HEIGHT_SCAN_DIM = 65  # 13 x 5 wide-FOV scanner [-0.25, +0.95] x [-0.32, +0.32]
    STONE_LOOKAHEAD_DIM = 8  # [active_flag, req_leg_side(+1=L,-1=R), dx1, dy1, dz1, dx2, dy2, dz2]
    POLICY_OBS_DIM = POLICY_OBS_FRAME_DIM * POLICY_HISTORY_LEN + HEIGHT_SCAN_DIM + STONE_LOOKAHEAD_DIM  # 428
    CRITIC_OBS_DIM = 80 + HEIGHT_SCAN_DIM + 10  # 155
    AMP_OBS_DIM = 116
    AMP_HISTORY_LEN = 4

    def __init__(
        self,
        xml_path: str,
        tmap: TerrainMap,
        motion_frames_list: list[np.ndarray],
        motion_joint_names: list[str],
        motion_key_pos_names: list[str],
        seed: int = 0,
        enable_noise: bool = True,
        prob_rsi: float = 0.0,
        episode_length_s: float = 24.0,
        shared_model: mujoco.MjModel | None = None,
        stage: str = "slope",
        max_difficulty: int = 2,
        lateral_arm_scale: bool = True,
    ):
        self.rng = np.random.default_rng(seed)
        self.tmap = tmap
        self.scanner = HeightScanner()
        self.enable_noise = enable_noise
        self.prob_rsi = prob_rsi
        self.stage = stage
        self.max_difficulty = int(max_difficulty)
        self.lateral_arm_scale = bool(lateral_arm_scale)

        if shared_model is not None:
            self.model = shared_model
        else:
            self.model = mujoco.MjModel.from_xml_path(xml_path)
            self.model.opt.timestep = 0.005

        self.decimation = 4
        self.step_dt = self.model.opt.timestep * self.decimation  # 0.02s (50 Hz)
        self.max_episode_steps = int(round(episode_length_s / self.step_dt))
        self.data = mujoco.MjData(self.model)

        # Joint & body mappings
        self.mj_joint_names = [
            mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, i) for i in range(1, self.model.njnt)
        ]
        assert len(self.mj_joint_names) == 21
        self.policy2mj = np.array([self.mj_joint_names.index(n) for n in ISAACLAB_JOINT_NAMES], dtype=np.int32)
        self.mj2policy = np.array([ISAACLAB_JOINT_NAMES.index(n) for n in self.mj_joint_names], dtype=np.int32)

        self.mj2motion_jnt = np.array([self.mj_joint_names.index(n) for n in motion_joint_names], dtype=np.int32)
        self.motion2mj_jnt = np.array([motion_joint_names.index(n) for n in self.mj_joint_names], dtype=np.int32)
        self.motion_body_ids = np.array(
            [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, n) for n in motion_key_pos_names],
            dtype=np.int32,
        )

        # Official PD gains, effort limits, default poses, action scales
        self.kp = np.zeros(21, dtype=np.float64)
        self.kd = np.zeros(21, dtype=np.float64)
        self.effort_limit = np.zeros(21, dtype=np.float64)
        self.default_qpos_mj = np.zeros(21, dtype=np.float64)
        self.action_scale_mj = np.zeros(21, dtype=np.float64)
        self.jnt_range_low = np.zeros(21, dtype=np.float64)
        self.jnt_range_high = np.zeros(21, dtype=np.float64)

        for i, name in enumerate(self.mj_joint_names):
            kp, kd, eff = _joint_params(name)
            self.kp[i] = kp
            self.kd[i] = kd
            self.effort_limit[i] = eff
            self.default_qpos_mj[i] = OFFICIAL_DEFAULT_POS.get(name, 0.0)
            base_scale = 0.25 * eff / kp
            # v15: Restore official 2.5x arm scale so warm-starting from bumi_lateral_sota_v8_175.pt matches iter-0 gait
            if self.lateral_arm_scale and ("arm" in name or "elbow" in name):
                self.action_scale_mj[i] = 2.5 * base_scale
            else:
                self.action_scale_mj[i] = base_scale
            self.jnt_range_low[i] = self.model.jnt_range[i + 1, 0]
            self.jnt_range_high[i] = self.model.jnt_range[i + 1, 1]
            if "ankle" in name:
                self.model.dof_armature[6 + i] = 0.01

        self.default_qpos_policy = self.default_qpos_mj[self.policy2mj]
        self.ankle_roll_mj_idx = np.array(
            [self.mj_joint_names.index("l_ankle_roll_joint"), self.mj_joint_names.index("r_ankle_roll_joint")],
            dtype=np.int32,
        )
        self.waist_yaw_mj_idx = self.mj_joint_names.index("waist_yaw_joint")
        self.hip_yaw_mj_idx = np.array(
            [self.mj_joint_names.index("l_leg_yaw_joint"), self.mj_joint_names.index("r_leg_yaw_joint")],
            dtype=np.int32,
        )
        # Official nohim_21dof_amp_cfg.py joint_deviation_leg indices (hip_yaw + hip_roll + ankle_roll)
        self.leg_dev_mj_idx = np.array(
            [
                self.mj_joint_names.index("l_leg_yaw_joint"),
                self.mj_joint_names.index("r_leg_yaw_joint"),
                self.mj_joint_names.index("l_leg_roll_joint"),
                self.mj_joint_names.index("r_leg_roll_joint"),
                self.mj_joint_names.index("l_ankle_roll_joint"),
                self.mj_joint_names.index("r_ankle_roll_joint"),
            ],
            dtype=np.int32,
        )
        self.arm_mj_idx = np.array(
            [i for i, n in enumerate(self.mj_joint_names) if ("arm" in n or "elbow" in n)],
            dtype=np.int32,
        )

        # Body & geom ids (all terrain geoms live in geom_group == 2!)
        self.base_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "base_link")
        self.waist_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "waist_yaw_link")
        self.l_foot_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "l_ankle_roll_link")
        self.r_foot_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "r_ankle_roll_link")
        self.l_knee_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "l_knee_pitch_link")
        self.r_knee_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "r_knee_pitch_link")
        self.l_foot_geoms = {g for g in range(self.model.ngeom) if self.model.geom_bodyid[g] == self.l_foot_body_id}
        self.r_foot_geoms = {g for g in range(self.model.ngeom) if self.model.geom_bodyid[g] == self.r_foot_body_id}
        self.terrain_geom_ids = {g for g in range(self.model.ngeom) if self.model.geom_group[g] == 2}
        self.nominal_waist_mass = float(self.model.body_mass[self.waist_body_id])

        # Group lanes by terrain_type and difficulty
        self.lanes_by_type: dict[str, list[LaneSpec]] = {}
        for ln in self.tmap.lanes:
            if ln.terrain_type == "combo":
                continue
            self.lanes_by_type.setdefault(ln.terrain_type, []).append(ln)
        for k in self.lanes_by_type:
            self.lanes_by_type[k].sort(key=lambda s: s.difficulty)

        # Pre-cache stair tread centers (cx, hx, top_z) per lane + full combo straight road
        self.stair_treads_by_lane: dict[str, np.ndarray] = {}
        all_stair_rows: list[list[float]] = []
        for b in self.tmap.boxes:
            if b.kind == "stair" and b.lane_name:
                row = [b.cx, b.hx, b.top_z]
                self.stair_treads_by_lane.setdefault(b.lane_name, []).append(row)
                all_stair_rows.append(row)
        for lname, rows in list(self.stair_treads_by_lane.items()):
            self.stair_treads_by_lane[lname] = np.asarray(rows, dtype=np.float64)
        if all_stair_rows:
            self.stair_treads_by_lane["combo_parkour"] = np.asarray(all_stair_rows, dtype=np.float64)
        # Pre-cache virtual vs real-pit stepping-stone lanes (v10)
        self.virtual_stone_lanes: list[LaneSpec] = [
            ln for ln in self.lanes_by_type.get("stones", []) if getattr(ln, "is_virtual_pit", False)
        ]
        self.real_stone_lanes: list[LaneSpec] = [
            ln for ln in self.lanes_by_type.get("stones", []) if not getattr(ln, "is_virtual_pit", False)
        ]
        self.stones_x_start = 1e9
        self.stones_base_z = 0.35
        self.all_stone_centers: list[list[float]] = []
        self._road_segments: list[tuple[float, float, str, int, float]] = []

        self.motion_frames_list = motion_frames_list

        # Curriculum & episode state (v10: real-pit starts at L1=1 and advances after 2 consecutive passes)
        self.cur_difficulty = 1 if stage in ("stones_curriculum", "stones") else 0
        self.stone_success_streak = 0
        self.penalty_scale = 1.0
        self.current_lane: LaneSpec = self.tmap.lane_by_name["flat_base"]
        self.spawn_x = 0.0
        self.max_x_reached = 0.0

        # Buffers
        self.policy_hist = np.zeros((self.POLICY_HISTORY_LEN, self.POLICY_OBS_FRAME_DIM), dtype=np.float32)
        self.amp_hist = np.zeros((self.AMP_HISTORY_LEN, self.AMP_OBS_DIM), dtype=np.float32)
        self.last_action_policy = np.zeros(21, dtype=np.float64)
        self.prev2_action_policy = np.zeros(21, dtype=np.float64)
        self.prev_qvel_mj = np.zeros(21, dtype=np.float64)
        self.cmd = np.array([0.6, 0.0, 0.0], dtype=np.float64)
        self.base_cmd_vx = 0.6
        self.step_count = 0
        self.feet_air_time = np.zeros(2, dtype=np.float64)
        self.last_feet_air_time = np.zeros(2, dtype=np.float64)
        self.last_contacts = np.ones(2, dtype=bool)
        self.ep_rew_sum = 0.0
        self.ep_progress = 0.0
        self.stall_steps = 0
        self.stall_ref_x = 0.0
        self.edge_step_streak = 0
        self.downstairs_hold_steps = 0
        self.stone_t1_idx = 0
        self.stone_hit_frames = 0
        self.stone_dwell_steps = 0
        self.stone_just_advanced = False
        self.stone_just_finished = False
        self.stone_seq_done = False
        self.stone0_err_m = float("nan")
        self.kp_scale = np.ones(21, dtype=np.float64)
        self.kd_scale = np.ones(21, dtype=np.float64)

    def _combo_segment_at_x(self, x: float) -> tuple[str, int, float]:
        """Return (terrain_type, difficulty, recommended_vx) for continuous combo_parkour at world x."""
        for x0, x1, tt, diff, rvx in self._road_segments:
            if x0 <= x <= x1:
                return tt, diff, rvx
        if self._road_segments:
            _, _, tt, diff, rvx = self._road_segments[-1]
            return tt, diff, rvx
        return "flat", 0, 0.60

    def _target_base_z(self) -> float:
        """Terrain-adaptive nominal base height (gentle knee crouch on slopes and stairs)."""
        if self.current_lane.terrain_type == "slope":
            return (0.465, 0.450, 0.440)[min(self.current_lane.difficulty, 2)]
        if self.current_lane.terrain_type == "stairs":
            return (0.450, 0.435, 0.415)[min(self.current_lane.difficulty, 2)]
        if self.current_lane.terrain_type == "stones":
            return 0.445
        return 0.455

    def _sample_lane_cmd(self) -> np.ndarray:
        """v17: Calm 0.50 m/s flat walking (0.45-0.55) while keeping brisk stones speed (0.52-0.64)."""
        if self.current_lane.terrain_type == "stones":
            vx = float(self.rng.uniform(0.52, 0.64))
        else:
            vx = float(self.rng.uniform(0.45, 0.55))
        return np.array([vx, 0.0, 0.0], dtype=np.float64)

    def _select_lane(self, forced_lane_name: str | None = None) -> LaneSpec:
        if forced_lane_name is not None:
            return self.tmap.lane_by_name[forced_lane_name]
        weights = STAGE_LANE_WEIGHTS.get(self.stage, STAGE_LANE_WEIGHTS["stones_curriculum"])
        types = list(weights.keys())
        probs = np.array([weights[t] for t in types], dtype=np.float64)
        probs /= probs.sum()
        chosen_type = str(self.rng.choice(types, p=probs))
        if chosen_type == "flat":
            return self.lanes_by_type["flat"][0]
        # Stage A: BeamDojo Stage-1 virtual-pit lane
        if self.stage in ("stones_virtual", "stones_pad") and self.virtual_stone_lanes:
            return self.virtual_stone_lanes[0]
        # Stage B: Real-pit 5-level adaptive curriculum (L1 .. max_difficulty)
        real_cands = self.real_stone_lanes
        if not real_cands:
            return self.lanes_by_type["stones"][0]
        max_idx = min(max(0, self.max_difficulty - 1), len(real_cands) - 1)
        cur_idx = min(max(0, self.cur_difficulty - 1), max_idx)
        if cur_idx > 0 and self.rng.random() < 0.25:
            cur_idx = int(self.rng.integers(0, cur_idx + 1))
        return real_cands[cur_idx]

    def _compute_contacts(self) -> tuple[np.ndarray, np.ndarray, bool, np.ndarray, np.ndarray]:
        """Return (fz_world[2], foot_contact_bool[2], has_undesired_contact, fxy_world[2], riser_hit[2]).

        Rotates MuJoCo contact-local forces into world frame via con.frame[0:9] so:
        - horizontal riser smashes (|con.frame[2]| < 0.5) are detected as riser_hit rather than vertical stance;
        - contacts[i] is True ONLY when world vertical support force fz_world[i] > 10 N.
        """
        fz_world = np.zeros(2, dtype=np.float64)
        fxy_world = np.zeros(2, dtype=np.float64)
        riser_hit = np.zeros(2, dtype=bool)
        undesired = False
        c_force = np.zeros(6, dtype=np.float64)
        for i in range(self.data.ncon):
            con = self.data.contact[i]
            g1, g2 = con.geom1, con.geom2
            g1_t = g1 in self.terrain_geom_ids
            g2_t = g2 in self.terrain_geom_ids
            if not (g1_t ^ g2_t):
                continue
            other = g2 if g1_t else g1
            mujoco.mj_contactForce(self.model, self.data, i, c_force)
            fn = abs(c_force[0])
            if other in self.l_foot_geoms:
                idx_f = 0
            elif other in self.r_foot_geoms:
                idx_f = 1
            else:
                if fn > 2.0:
                    undesired = True
                continue
            frame = con.frame
            fw_x = c_force[0] * frame[0] + c_force[1] * frame[3] + c_force[2] * frame[6]
            fw_y = c_force[0] * frame[1] + c_force[1] * frame[4] + c_force[2] * frame[7]
            fw_z = c_force[0] * frame[2] + c_force[1] * frame[5] + c_force[2] * frame[8]
            fz_world[idx_f] += abs(fw_z)
            fxy_world[idx_f] += float(np.hypot(fw_x, fw_y))
            if fn > 10.0 and abs(float(frame[2])) < 0.5:
                riser_hit[idx_f] = True
        for idx_f in (0, 1):
            if fxy_world[idx_f] > 15.0 and fxy_world[idx_f] > 2.5 * fz_world[idx_f]:
                riser_hit[idx_f] = True
        return fz_world, fz_world > 10.0, undesired, fxy_world, riser_hit

    def _get_amp_obs_frame(self, contacts: np.ndarray) -> np.ndarray:
        """Exact 116-dim AMP observation matching MotionLoaderBumi."""
        q_mj = self.data.qpos[7:28]
        dq_mj = self.data.qvel[6:27]
        q_motion = q_mj[self.mj2motion_jnt]
        dq_motion = dq_mj[self.mj2motion_jnt]
        root_pos = self.data.xpos[self.base_body_id]
        key_pos = (self.data.xpos[self.motion_body_ids] - root_pos).reshape(-1)
        q_wxyz = self.data.qpos[3:7]
        base_lin_vel = _quat_rotate_inverse(q_wxyz, self.data.qvel[0:3])
        base_ang_vel = self.data.qvel[3:6]
        return np.concatenate(
            [q_motion, key_pos, base_lin_vel, base_ang_vel, dq_motion, contacts.astype(np.float64)]
        ).astype(np.float32)

    def _get_active_stones(self) -> list:
        return self.current_lane.stone_centers or (
            self.all_stone_centers if self.current_lane.terrain_type == "combo" else []
        )

    def _get_stone_lookahead_8d(self, base_pos: np.ndarray, yaw: float) -> np.ndarray:
        """Return 8-dim 2-step lookahead for Actor: [active, req_leg(+1=L,-1=R), dx1, dy1, dz1, dx2, dy2, dz2].

        Wide-FOV lookahead: activates within [-0.30, +1.05] m of T1 (matching our 0.95 m forward heightmap)
        so the policy has 3 full steps of lead time to align its leg phase before Stone #1.
        """
        out = np.zeros(self.STONE_LOOKAHEAD_DIM, dtype=np.float32)
        in_stones = bool(self.current_lane.use_raw_base_height)
        stones = self._get_active_stones()
        if (not in_stones) or (not stones) or self.stone_seq_done:
            return out
        idx1 = min(self.stone_t1_idx, len(stones) - 1)
        idx2 = min(idx1 + 1, len(stones) - 1)
        t1, t2 = stones[idx1], stones[idx2]
        dx1_world = float(t1[0]) - float(base_pos[0])
        if dx1_world > 1.05 or dx1_world < -0.30:
            return out
        lane_yc = float(self.current_lane.y_center)
        out[0] = 1.0
        out[1] = 1.0 if float(t1[1]) >= lane_yc else -1.0
        cy, sy = np.cos(-yaw), np.sin(-yaw)
        sole_ref_z = float(base_pos[2]) - BUMI_STAND_BASE_Z
        for k, sc in enumerate((t1, t2)):
            dx = float(sc[0]) - float(base_pos[0])
            dy = float(sc[1]) - float(base_pos[1])
            dz = float(sc[2]) - sole_ref_z
            out[2 + 3 * k + 0] = float(np.clip(cy * dx - sy * dy, -1.5, 1.5))
            out[2 + 3 * k + 1] = float(np.clip(sy * dx + cy * dy, -1.5, 1.5))
            out[2 + 3 * k + 2] = float(np.clip(dz, -0.5, 0.5))
        return out

    def _get_next_stones_rel(self, base_pos: np.ndarray, yaw: float) -> np.ndarray:
        """Return relative (dx, dy, dz) in yaw frame to next 2 stones (6-dim) synced with (t1, t2) state machine."""
        return self._get_stone_lookahead_8d(base_pos, yaw)[2:8].copy()

    def _get_obs_frames(self, contacts: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        q_wxyz = self.data.qpos[3:7]
        roll, pitch = _quat_to_euler_rp(q_wxyz[0], q_wxyz[1], q_wxyz[2], q_wxyz[3])
        yaw = _quat_to_yaw(q_wxyz)
        base_pos = self.data.qpos[0:3]
        base_ang_vel = self.data.qvel[3:6].copy()
        base_lin_vel = _quat_rotate_inverse(q_wxyz, self.data.qvel[0:3])

        q_rel_policy = self.data.qpos[7:28][self.policy2mj] - self.default_qpos_policy
        dq_policy = self.data.qvel[6:27][self.policy2mj]

        clean_frame = np.concatenate(
            [self.cmd, base_ang_vel, [roll, pitch], q_rel_policy, dq_policy, self.last_action_policy]
        ).astype(np.float32)

        # 45-dim local height scan zero-centered at BUMI_STAND_BASE_Z (4x gain into [-2, 2]):
        # clamp pit drop at +0.16 m so 12 cm and 35 cm pits look identical (no cliff-braking shock!)
        hscan_raw, _, _ = self.scanner.scan_analytical(self.tmap, base_pos, yaw)
        hscan_centered = np.clip(hscan_raw - BUMI_STAND_BASE_Z, -0.35, 0.16)
        hscan_clean = np.clip(hscan_centered * 4.0, -2.0, 2.0).astype(np.float32)
        if self.enable_noise:
            hscan_pol = np.clip(
                (hscan_centered + self.rng.uniform(-0.015, 0.015, size=self.HEIGHT_SCAN_DIM).astype(np.float32)) * 4.0,
                -2.0,
                2.0,
            ).astype(np.float32)
            noisy = clean_frame.copy()
            noisy[3:6] += self.rng.uniform(-0.15, 0.15, size=3).astype(np.float32)
            noisy[6:8] += self.rng.uniform(-0.02, 0.02, size=2).astype(np.float32)
            noisy[8:29] += self.rng.uniform(-0.03, 0.03, size=21).astype(np.float32)
            noisy[29:50] += self.rng.uniform(-0.3, 0.3, size=21).astype(np.float32)
            policy_frame = noisy
        else:
            hscan_pol = hscan_clean.copy()
            policy_frame = clean_frame

        # Support height reference (RPL mask: raw platform z on stepping stones!)
        if self.current_lane.use_raw_base_height:
            support_z = float(self.current_lane.spawn_xyz[2])
        else:
            support_z = float(self.tmap.query_height(base_pos[0:1], base_pos[1:2])[0])
        base_z_rel = float(base_pos[2] - support_z)

        # Foot clearances & overhang ratios (for critic + reward)
        lf_pos = self.data.xpos[self.l_foot_body_id]
        rf_pos = self.data.xpos[self.r_foot_body_id]
        lf_gz = float(self.tmap.query_height(lf_pos[0:1], lf_pos[1:2])[0])
        rf_gz = float(self.tmap.query_height(rf_pos[0:1], rf_pos[1:2])[0])
        foot_clearance = np.array([lf_pos[2] - 0.04 - lf_gz, rf_pos[2] - 0.04 - rf_gz], dtype=np.float32)

        lf_yaw = _quat_to_yaw(self.data.xquat[self.l_foot_body_id])
        rf_yaw = _quat_to_yaw(self.data.xquat[self.r_foot_body_id])
        foot_overhang = np.array(
            [
                self.scanner.sample_foot_overhang(self.tmap, lf_pos, lf_yaw),
                self.scanner.sample_foot_overhang(self.tmap, rf_pos, rf_yaw),
            ],
            dtype=np.float32,
        )
        stone_lookahead = self._get_stone_lookahead_8d(base_pos, yaw)
        next_stones = stone_lookahead[2:8].copy()

        critic_obs = np.concatenate(
            [
                clean_frame,                                   # 71
                base_lin_vel.astype(np.float32),               # 3
                contacts.astype(np.float32),                   # 2
                np.array([base_z_rel], dtype=np.float32),      # 1
                np.zeros(3, dtype=np.float32),                 # 3 (reserved slot matching 80-dim SOTA critic)
                hscan_clean,                                   # 45
                foot_clearance,                                # 2
                foot_overhang,                                 # 2
                next_stones,                                   # 6
            ]
        ).astype(np.float32)

        return policy_frame, hscan_pol, stone_lookahead, critic_obs, foot_overhang

    def reset(
        self,
        fixed_cmd: np.ndarray | None = None,
        forced_lane: str | None = None,
        force_default: bool = False,
    ) -> dict[str, np.ndarray]:
        # Adaptive 5-level real-pit stepping-stone curriculum (advance after 2 consecutive full passes)
        if (
            self.step_count > 0
            and forced_lane is None
            and self.stage in ("stones_curriculum", "stones")
            and self.current_lane.terrain_type == "stones"
            and not getattr(self.current_lane, "is_virtual_pit", False)
        ):
            lane_len = max(1.0, self.current_lane.x_end - self.current_lane.spawn_xyz[0] - 1.5)
            prog_ratio = self.ep_progress / lane_len
            if self.stone_seq_done or prog_ratio >= 0.85:
                self.stone_success_streak += 1
                if self.stone_success_streak >= 2 and self.cur_difficulty < self.max_difficulty:
                    self.cur_difficulty += 1
                    self.stone_success_streak = 0
            elif prog_ratio < 0.25:
                self.stone_success_streak = 0
                if self.cur_difficulty > 1:
                    self.cur_difficulty -= 1

        mujoco.mj_resetData(self.model, self.data)
        self.step_count = 0
        self.last_action_policy[:] = 0.0
        self.prev2_action_policy[:] = 0.0
        self.feet_air_time[:] = 0.0
        self.last_feet_air_time[:] = 0.0
        self.last_contacts[:] = True
        self.ep_rew_sum = 0.0
        self.ep_progress = 0.0

        self.current_lane = self._select_lane(forced_lane)
        sx, sy, sz = self.current_lane.spawn_xyz

        # Full gait-phase spawn randomization on start deck + 25% focus on default [0.0, 0.08] m opposite-phase entry
        if self.enable_noise and not force_default:
            y_jit = 0.04 if self.current_lane.terrain_type == "stones" else 0.12
            if self.current_lane.terrain_type == "stones":
                if self.rng.random() < 0.25:
                    sx = sx + float(self.rng.uniform(0.0, 0.08))
                else:
                    sx = sx + float(self.rng.uniform(0.0, 0.70))
            else:
                sx = sx + float(self.rng.uniform(-0.18, 0.18))
            sy = sy + float(self.rng.uniform(-y_jit, y_jit))
            self.kp_scale = self.rng.uniform(0.90, 1.10, size=21)
            self.kd_scale = self.rng.uniform(0.90, 1.10, size=21)
            self.model.body_mass[self.waist_body_id] = max(
                1.0, self.nominal_waist_mass + float(self.rng.uniform(-0.35, 0.35))
            )
        else:
            self.kp_scale[:] = 1.0
            self.kd_scale[:] = 1.0
            self.model.body_mass[self.waist_body_id] = self.nominal_waist_mass

        if fixed_cmd is not None:
            self.cmd[:] = fixed_cmd
        else:
            self.cmd[:] = self._sample_lane_cmd()
        self.base_cmd_vx = float(self.cmd[0])
        # v15: Start initial cmd[0] at 0.10 m/s to match crisp 0.6s S-curve startup ramp
        if self.base_cmd_vx > 0.15:
            self.cmd[0] = 0.10

        ground_z = float(self.tmap.query_height(np.array([sx]), np.array([sy]))[0])
        self.data.qpos[0:3] = [sx, sy, ground_z + BUMI_STAND_BASE_Z]
        yaw0 = float(self.rng.uniform(-0.08, 0.08)) if (self.enable_noise and not force_default) else 0.0
        self.data.qpos[3:7] = [np.cos(0.5 * yaw0), 0.0, 0.0, np.sin(0.5 * yaw0)]
        self.data.qpos[7:28] = self.default_qpos_mj.copy()
        if self.enable_noise and not force_default:
            self.data.qpos[7:28] += self.rng.uniform(-0.03, 0.03, size=21)
        self.data.qpos[7:28] = np.clip(self.data.qpos[7:28], self.jnt_range_low, self.jnt_range_high)
        self.data.qvel[:] = 0.0

        mujoco.mj_forward(self.model, self.data)
        self.prev_qvel_mj = self.data.qvel[6:27].copy()
        self.spawn_x = float(self.data.qpos[0])
        self.max_x_reached = self.spawn_x
        self.stall_ref_x = self.spawn_x
        self.stall_steps = 0
        self.edge_step_streak = 0
        self.downstairs_hold_steps = 0
        self.stone_t1_idx = 0
        self.stone_hit_frames = 0
        self.stone_dwell_steps = 0
        self.stone_just_advanced = False
        self.stone_just_finished = False
        self.stone_seq_done = False
        self.stone0_err_m = float("nan")

        _, contacts, _, _, _ = self._compute_contacts()
        self.last_contacts = contacts.copy()
        p_frame, hscan_pol, stone_la, c_obs, _ = self._get_obs_frames(contacts)
        a_frame = self._get_amp_obs_frame(contacts)
        self.policy_hist[:] = p_frame
        self.amp_hist[:] = a_frame

        pol_obs = np.concatenate([self.policy_hist.reshape(-1), hscan_pol, stone_la], axis=0)
        return {
            "policy": pol_obs.astype(np.float32),
            "critic": c_obs,
            "discriminator": self.amp_hist.copy(),
        }

    def step(self, action_policy: np.ndarray) -> tuple[dict[str, np.ndarray], float, bool, bool, dict[str, Any]]:
        act_p = np.clip(np.asarray(action_policy, dtype=np.float64), -18.0, 18.0)
        act_mj = act_p[self.mj2policy]
        target_q_mj = self.default_qpos_mj + act_mj * self.action_scale_mj
        eff_kp = self.kp * self.kp_scale
        eff_kd = self.kd * self.kd_scale

        self.prev_qvel_mj = self.data.qvel[6:27].copy()
        torques_accum = np.zeros(21, dtype=np.float64)
        for _ in range(self.decimation):
            q = self.data.qpos[7:28]
            dq = self.data.qvel[6:27]
            tau = np.clip(eff_kp * (target_q_mj - q) - eff_kd * dq, -self.effort_limit, self.effort_limit)
            self.data.ctrl[:] = tau
            mujoco.mj_step(self.model, self.data)
            torques_accum += tau

        mean_tau = torques_accum / self.decimation
        self.step_count += 1

        forces, contacts, undesired_contact, tang_forces, riser_hit = self._compute_contacts()
        q_wxyz = self.data.qpos[3:7]
        roll, pitch = _quat_to_euler_rp(q_wxyz[0], q_wxyz[1], q_wxyz[2], q_wxyz[3])
        yaw = _quat_to_yaw(q_wxyz)
        vel_yaw = _quat_rotate_yaw_inverse(q_wxyz, self.data.qvel[0:3])
        ang_vel_w_z = float(_quat_apply(q_wxyz, self.data.qvel[3:6])[2])
        base_pos = self.data.qpos[0:3]
        base_z = float(base_pos[2])

        # v15: Dedicated Flat Walking + Stepping Stones (all dead slope/stairs/combo branches removed)
        y_signed = float(base_pos[1]) - self.current_lane.y_center
        y_err = abs(y_signed)
        nominal_vx = self.base_cmd_vx

        # v15: Crisp 0.6s (30-step) S-curve startup ramp from 0.10 -> nominal_vx
        in_startup = bool(self.step_count <= 30 and nominal_vx > 0.15)
        if in_startup:
            t_ramp = float(self.step_count) / 30.0
            s_curve = t_ramp * t_ramp * (3.0 - 2.0 * t_ramp)
            eff_base_vx = 0.10 + (nominal_vx - 0.10) * s_curve
        else:
            eff_base_vx = nominal_vx

        in_stones_zone = bool(self.current_lane.use_raw_base_height)
        if in_stones_zone:
            target_yaw = float(np.clip(-0.6 * y_signed, -0.25, 0.25))
            yaw_err = _wrap_angle(target_yaw - yaw)
            self.cmd[0] = eff_base_vx
            self.cmd[2] = float(np.clip(0.8 * yaw_err, -0.25, 0.25))
        else:
            self.cmd[0] = eff_base_vx
            self.cmd[2] = 0.0

        # Support height reference
        if in_stones_zone:
            support_z = float(self.current_lane.spawn_xyz[2])
        else:
            support_z = float(self.tmap.query_height(base_pos[0:1], base_pos[1:2])[0])
        base_z_rel = base_z - support_z

        # Speed-capped forward progress along lane +X
        dx_prog = max(0.0, float(base_pos[0]) - self.max_x_reached)
        dx_capped = min(dx_prog, self.cmd[0] * self.step_dt)
        prog_w = 5.0 if in_stones_zone else 2.5
        r_progress_capped = prog_w * dx_capped
        self.max_x_reached = max(self.max_x_reached, float(base_pos[0]))
        self.ep_progress = self.max_x_reached - self.spawn_x

        # Pre-stone preparation zone: allow brief foot-order alignment before Stone #1
        stones_list_pre = self._get_active_stones()
        in_stone_prep = bool(
            in_stones_zone
            and stones_list_pre
            and (not self.stone_seq_done)
            and self.stone_t1_idx == 0
            and 0.08 <= (float(stones_list_pre[0][0]) - float(base_pos[0])) <= 0.90
        )

        # Stall detector
        if self.cmd[0] >= 0.10:
            if float(base_pos[0]) >= self.stall_ref_x + 0.12:
                self.stall_ref_x = float(base_pos[0])
                self.stall_steps = 0
            else:
                self.stall_steps += 1
        else:
            self.stall_steps = 0
        stall_limit = 110 if in_stone_prep else (55 if in_stones_zone else 175)
        stalled = bool(self.cmd[0] >= 0.10 and self.stall_steps >= stall_limit)

        # Velocity gate
        vel_gate = float(np.clip(vel_yaw[0] / max(0.10, 0.65 * self.cmd[0]), 0.0, 1.0)) if self.cmd[0] >= 0.10 else 1.0
        if in_startup:
            gate_factor = 0.65 + 0.35 * vel_gate
        elif in_stone_prep:
            gate_factor = 0.35 + 0.65 * vel_gate
        elif in_stones_zone:
            gate_factor = vel_gate
        else:
            gate_factor = 0.25 + 0.75 * vel_gate

        # --- Core velocity & posture rewards (aligned with official nohim_21dof_amp_cfg.py) ---
        vx_w = 2.0 if in_stone_prep else 5.0
        r_vx = vx_w * np.exp(-((self.cmd[0] - vel_yaw[0]) ** 2) / (0.25 ** 2))
        if in_stones_zone:
            overspeed = max(0.0, float(vel_yaw[0]) - (self.cmd[0] + 0.08))
            r_overspeed = -8.0 * overspeed - 12.0 * (overspeed ** 2)
        else:
            overspeed = max(0.0, float(vel_yaw[0]) - (self.cmd[0] + 0.12))
            r_overspeed = -4.0 * (overspeed ** 2)
        r_vy = 2.5 * np.exp(-((self.cmd[1] - vel_yaw[1]) ** 2) / (0.25 ** 2)) * gate_factor
        r_wz = 2.5 * np.exp(-((self.cmd[2] - ang_vel_w_z) ** 2) / (0.25 ** 2)) * gate_factor

        # v15: Symmetric torso orientation + gentle lean guard outside [-0.06, +0.14] rad ([-3.4, +8.0] deg)
        if in_stones_zone:
            target_pitch = 0.04
            pitch_err = pitch - target_pitch
            r_flat = (
                1.4 * np.exp(-(roll * roll) / (0.16 ** 2))
                + 1.4 * np.exp(-(pitch_err * pitch_err) / (0.16 ** 2))
            ) * gate_factor - 6.0 * (roll * roll) - 6.0 * (pitch_err * pitch_err)
        else:
            target_pitch = 0.02
            pitch_err = pitch - target_pitch
            r_flat = (
                1.2 * np.exp(-(roll * roll) / (0.18 ** 2))
                + 1.2 * np.exp(-(pitch_err * pitch_err) / (0.18 ** 2))
            ) * gate_factor - 4.0 * (roll * roll) - 4.0 * (pitch_err * pitch_err)
        lean_excess = max(0.0, -0.06 - pitch, pitch - 0.14)
        r_lean_guard = -12.0 * (lean_excess * lean_excess)

        # v15: Remove r_height on flat (official AMP has no base_height penalty); keep gentle guard on stones
        r_height = (-6.0 * ((base_z_rel - self._target_base_z()) ** 2)) if in_stones_zone else 0.0
        vz_w = float(self.data.qvel[2])
        r_vz = 0.0 if in_stones_zone else (-0.5 * (vz_w * vz_w))
        r_survive = 1.5 * gate_factor

        # v15: Fix flat_base centerline conflict (only yaw align on flat; lane centering on stones only)
        r_yaw_align = 1.5 * np.exp(-(yaw * yaw) / (0.20 ** 2)) * gate_factor - 1.0 * (yaw * yaw)
        if in_stones_zone:
            r_lane_center = 3.0 * np.exp(-(y_err * y_err) / (0.18 ** 2)) * gate_factor - 2.0 * (y_err * y_err)
            r_world_vy = -1.2 * (float(self.data.qvel[1]) ** 2)
            r_heading = r_yaw_align + r_lane_center + r_world_vy
        else:
            r_heading = r_yaw_align

        # Torso angular velocity damping
        ang_xy2 = float(self.data.qvel[3] ** 2 + self.data.qvel[4] ** 2)
        r_ang_vel_xy = (-0.25 if in_stones_zone else -0.10) * ang_xy2

        # Idle penalty: ZERO during 0.6s startup & pre-stone prep
        if in_startup or in_stone_prep:
            idle_w, idle_frac = 0.0, 0.0
        elif in_stones_zone:
            idle_w, idle_frac = 6.0, 0.72
        else:
            idle_w, idle_frac = 2.0, 0.55
        r_idle = (
            -idle_w * (self.cmd[0] - max(0.0, float(vel_yaw[0])))
            if (idle_w > 0.0 and self.cmd[0] >= 0.10 and vel_yaw[0] < idle_frac * self.cmd[0])
            else 0.0
        )

        # Feet air time & single support (v17: eliminate flat-ground shuffling via 0.22s stride reward + <0.20s anti-shuffle)
        first_contact = contacts & (~self.last_contacts)
        pre_air_time = self.feet_air_time.copy()
        is_moving_cmd = self.cmd[0] >= 0.10
        if is_moving_cmd:
            if in_stones_zone:
                r_air = 1.8 * float(np.sum(np.clip(pre_air_time - 0.12, 0.0, 0.25) * first_contact))
            else:
                # Flat ground: reward calm full strides (0.22-0.44s) & actively penalize quick shuffling (<0.20s)
                r_air = 4.0 * float(np.sum(np.clip(pre_air_time - 0.22, 0.0, 0.22) * first_contact))
                if not in_startup:
                    r_air -= 6.0 * float(np.sum(np.clip(0.20 - pre_air_time, 0.0, 0.20) * first_contact))
        else:
            r_air = 0.0
        for idx_f in (0, 1):
            if first_contact[idx_f]:
                self.last_feet_air_time[idx_f] = pre_air_time[idx_f]
        if is_moving_cmd:
            sym_air_w = 0.8 if in_stones_zone else 1.0
            r_air -= sym_air_w * abs(float(self.last_feet_air_time[0] - self.last_feet_air_time[1]))
        self.feet_air_time = np.where(contacts, 0.0, self.feet_air_time + self.step_dt)
        self.last_contacts = contacts.copy()
        num_c = int(contacts[0]) + int(contacts[1])
        if is_moving_cmd:
            if in_startup:
                r_single = 0.5 if num_c == 1 else (0.3 if num_c == 2 else -0.3)
            else:
                r_single = 0.6 if num_c == 1 else (0.0 if num_c == 2 else -0.3)
        else:
            r_single = 0.4 if num_c == 2 else -0.2

        # v15: Body-frame lateral anti-collision (prevents duck-footed gait from 2D Euclidean distance penalty)
        lf_pos = self.data.xpos[self.l_foot_body_id]
        rf_pos = self.data.xpos[self.r_foot_body_id]
        lk_pos = self.data.xpos[self.l_knee_body_id]
        rk_pos = self.data.xpos[self.r_knee_body_id]
        foot_rel_body = _quat_rotate_yaw_inverse(q_wxyz, lf_pos - rf_pos)
        knee_rel_body = _quat_rotate_yaw_inverse(q_wxyz, lk_pos - rk_pos)
        r_close = -2.5 * max(0.0, 0.14 - abs(float(foot_rel_body[1]))) - 2.5 * max(0.0, 0.12 - abs(float(knee_rel_body[1])))

        # Update (t1, t2) stepping-stone target state machine BEFORE computing obs & rewards (v8 brisk 2-frame advance)
        self.stone_just_advanced = False
        self.stone_just_finished = False
        stones_list = self._get_active_stones()
        if in_stones_zone and stones_list and not self.stone_seq_done:
            t1_cur = stones_list[self.stone_t1_idx]
            # Only accumulate anti-linger dwell AFTER stepping onto Stone #1 (never rush pre-stone foot alignment!)
            if self.stone_t1_idx >= 1 and (float(t1_cur[0]) - float(base_pos[0]) <= 0.45):
                self.stone_dwell_steps += 1
            lane_yc_sm = float(self.current_lane.y_center)
            req_f = 0 if float(t1_cur[1]) >= lane_yc_sm else 1
            req_bid = self.l_foot_body_id if req_f == 0 else self.r_foot_body_id
            req_fpos = lf_pos if req_f == 0 else rf_pos
            req_fyaw = _quat_to_yaw(self.data.xquat[req_bid])
            req_scx = float(req_fpos[0]) + 0.0275 * float(np.cos(req_fyaw))
            req_scy = float(req_fpos[1]) + 0.0275 * float(np.sin(req_fyaw))
            t1_hx = 0.5 * float(t1_cur[3]) if len(t1_cur) >= 4 else 0.11
            t1_hy = 0.5 * float(t1_cur[4]) if len(t1_cur) >= 5 else 0.07
            # v12: Strict Stone #1 landing criterion (strictly inside stone + <=5% overhang; no edge grazing!)
            if self.stone_t1_idx == 0:
                in_t1_box = bool(
                    contacts[req_f]
                    and abs(req_scx - float(t1_cur[0])) <= max(0.04, t1_hx - 0.02)
                    and abs(req_scy - float(t1_cur[1])) <= max(0.03, t1_hy - 0.02)
                )
                if in_t1_box:
                    req_ov0 = float(self.scanner.sample_foot_overhang(self.tmap, req_fpos, req_fyaw))
                    in_t1 = bool(req_ov0 <= 0.05)
                else:
                    in_t1 = False
                if contacts[req_f] and abs(req_scx - float(t1_cur[0])) <= (t1_hx + 0.06) and not np.isfinite(self.stone0_err_m):
                    self.stone0_err_m = float(np.hypot(req_scx - float(t1_cur[0]), req_scy - float(t1_cur[1])))
            else:
                in_t1 = bool(
                    contacts[req_f]
                    and abs(req_scx - float(t1_cur[0])) <= (t1_hx + 0.03)
                    and abs(req_scy - float(t1_cur[1])) <= (t1_hy + 0.03)
                )
            if in_t1:
                self.stone_hit_frames += 1
            else:
                self.stone_hit_frames = 0
            if self.stone_hit_frames >= 2:
                hit_err = float(np.hypot(req_scx - float(t1_cur[0]), req_scy - float(t1_cur[1])))
                self.last_stone_hit_err_m = hit_err
                if self.stone_t1_idx == 0:
                    self.stone0_err_m = hit_err
                self.stone_just_advanced = True
                self.stone_t1_idx += 1
                self.stone_hit_frames = 0
                self.stone_dwell_steps = 0
                if self.stone_t1_idx >= len(stones_list):
                    self.stone_seq_done = True
                    self.stone_just_finished = True
            elif float(base_pos[0]) > float(t1_cur[0]) + 0.24:
                self.stone_t1_idx += 1
                self.stone_hit_frames = 0
                self.stone_dwell_steps = 0
                if self.stone_t1_idx >= len(stones_list):
                    self.stone_seq_done = True
                    self.stone_just_finished = True

        # RPL-inspired terrain penalties (scaled by penalty_scale curriculum)
        ps = self.penalty_scale
        p_frame, hscan_pol, stone_la, c_obs, foot_overhang = self._get_obs_frames(contacts)

        # 1. BeamDojo 15-point foot-sole overhang & feet-flat constraints (stones only; flat handled in 4b)
        r_foothold = 0.0
        max_stance_ov = 0.0
        if in_stones_zone:
            for idx_f, bid, fpos in ((0, self.l_foot_body_id, lf_pos), (1, self.r_foot_body_id, rf_pos)):
                if contacts[idx_f]:
                    ov = float(foot_overhang[idx_f])
                    max_stance_ov = max(max_stance_ov, ov)
                    fq = self.data.xquat[bid]
                    f_roll, f_pitch = _quat_to_euler_rp(fq[0], fq[1], fq[2], fq[3])
                    f_tilt2 = f_roll * f_roll + f_pitch * f_pitch
                    r_foothold -= 10.0 * ov + 2.0 * f_tilt2
                    if ov <= 0.05 and f_tilt2 < (0.15 ** 2):
                        r_foothold += 3.0 * gate_factor
            if max_stance_ov > 0.40:
                r_progress_capped = 0.0
                r_vx *= max(0.0, 1.0 - max_stance_ov)
        self.edge_step_streak = 0

        # 2. World-frame side-bump / stumble penalty (stones only)
        r_stumble = 0.0
        if in_stones_zone:
            any_riser_hit = False
            for idx_f in (0, 1):
                if riser_hit[idx_f]:
                    r_stumble -= 8.0
                    any_riser_hit = True
            if any_riser_hit:
                r_progress_capped = 0.0

        # 3. Stepping-stone v15: split one-shot milestone pulse vs dense shaping (inside base_rew!)
        r_stone_pulse = 0.0
        r_stone_dense = 0.0
        r_stone_pen = 0.0
        wrong_first_foot = False
        stone_ref_z = float(self.current_lane.spawn_xyz[2])
        is_virtual_pit = bool(getattr(self.current_lane, "is_virtual_pit", False))
        if in_stones_zone and stones_list:
            lane_yc = float(self.current_lane.y_center)
            if abs(y_signed) > 0.12:
                r_stone_pen -= 14.0 * ((abs(y_signed) - 0.12) ** 2)
            # v16: Precision-weighted one-shot milestone pulses (bullseye = 100%, edge-graze = 35%)
            if self.stone_just_advanced:
                hit_err = float(getattr(self, "last_stone_hit_err_m", 0.08))
                acc_mult = 0.35 + 0.65 * float(np.exp(-(hit_err * hit_err) / (0.05 ** 2)))
                r_stone_pulse += (120.0 if self.stone_t1_idx == 1 else 65.0) * acc_mult
            if self.stone_just_finished:
                r_stone_pulse += 100.0
            sole_cxs = [0.0, 0.0]
            sole_cys = [0.0, 0.0]
            for idx_f, bid, fpos in ((0, self.l_foot_body_id, lf_pos), (1, self.r_foot_body_id, rf_pos)):
                fyaw = _quat_to_yaw(self.data.xquat[bid])
                sole_cx = float(fpos[0]) + 0.0275 * float(np.cos(fyaw))
                sole_cy = float(fpos[1]) + 0.0275 * float(np.sin(fyaw))
                sole_cxs[idx_f] = sole_cx
                sole_cys[idx_f] = sole_cy
                sole_z = float(fpos[2]) - 0.04
                if idx_f == 0 and sole_cy < lane_yc - 0.01:
                    r_stone_pen -= 6.0 * float(lane_yc - 0.01 - sole_cy)
                elif idx_f == 1 and sole_cy > lane_yc + 0.01:
                    r_stone_pen -= 6.0 * float(sole_cy - (lane_yc + 0.01))
                if is_virtual_pit:
                    if contacts[idx_f]:
                        gz_f = float(self.tmap.query_height(np.array([sole_cx]), np.array([sole_cy]))[0])
                        if gz_f < stone_ref_z - 0.10:
                            r_stone_pen -= 12.0
                else:
                    if sole_z < stone_ref_z - 0.06:
                        r_stone_pen -= 6.0 * float(stone_ref_z - 0.06 - sole_z)
            if not self.stone_seq_done:
                t1 = stones_list[min(self.stone_t1_idx, len(stones_list) - 1)]
                t2 = stones_list[min(self.stone_t1_idx + 1, len(stones_list) - 1)]
                dx1_w = float(t1[0]) - float(base_pos[0])
                req_f = 0 if float(t1[1]) >= lane_yc else 1
                other_f = 1 - req_f
                t1_hx = 0.5 * float(t1[3]) if len(t1) >= 4 else 0.12
                t1_hy = 0.5 * float(t1[4]) if len(t1) >= 5 else 0.09
                # (A) HARD first-stone leg-order enforcement + velocity-gated launch zone
                if self.stone_t1_idx == 0 and 0.0 <= dx1_w <= 0.90:
                    deck_edge_x = float(t1[0]) - t1_hx - 0.04
                    if sole_cxs[other_f] > deck_edge_x + 0.015:
                        r_stone_pen -= 20.0
                        if self.enable_noise and (sole_cxs[other_f] > deck_edge_x + 0.05 or contacts[other_f]):
                            wrong_first_foot = True
                    elif contacts[other_f] and (deck_edge_x - 0.24 <= sole_cxs[other_f] <= deck_edge_x - 0.05) and (not contacts[req_f]):
                        r_stone_dense += 4.0 * gate_factor
                # (B) Gate T1 aiming, wrong-foot guard, single-foot-per-stone & anti-linger inside [-0.30, +0.90]m
                if -0.30 <= dx1_w <= 0.90:
                    if (
                        contacts[other_f]
                        and abs(sole_cxs[other_f] - float(t1[0])) <= (t1_hx + 0.02)
                        and abs(sole_cys[other_f] - float(t1[1])) <= (t1_hy + 0.02)
                    ):
                        r_stone_pen -= 18.0
                    same_stone_double = bool(
                        self.stone_t1_idx >= 1
                        and dx1_w <= 0.45
                        and contacts[0]
                        and contacts[1]
                        and abs(sole_cxs[0] - sole_cxs[1]) < 0.14
                    )
                    if same_stone_double:
                        r_stone_pen -= 12.0
                    if self.stone_t1_idx >= 1 and self.stone_dwell_steps > 22:
                        r_stone_pen -= 0.50 * float(self.stone_dwell_steps - 22)
                    d_req = float(np.hypot(sole_cxs[req_f] - float(t1[0]), sole_cys[req_f] - float(t1[1])))
                    # v16: Strong dual-Gaussian bullseye center-landing reward (tight +-4.5cm peak + smooth +-12cm basin)
                    if self.stone_t1_idx == 0:
                        if d_req < 0.45 and is_moving_cmd:
                            r_stone_dense += 5.5 * float(np.exp(-(d_req * d_req) / (0.11 ** 2))) * gate_factor
                        if contacts[req_f] and d_req < 0.16:
                            r_stone_dense += (
                                18.0 * float(np.exp(-(d_req * d_req) / (0.045 ** 2)))
                                + 6.0 * float(np.exp(-(d_req * d_req) / (0.12 ** 2)))
                            ) * gate_factor
                    else:
                        if d_req < 0.45 and is_moving_cmd:
                            r_stone_dense += 5.0 * float(np.exp(-(d_req * d_req) / (0.13 ** 2))) * gate_factor
                        if contacts[req_f] and (not same_stone_double) and d_req < 0.16:
                            r_stone_dense += (
                                18.0 * float(np.exp(-(d_req * d_req) / (0.045 ** 2)))
                                + 6.0 * float(np.exp(-(d_req * d_req) / (0.12 ** 2)))
                            ) * gate_factor
                        # Midpoint CoM guidance once on stones (stone_t1_idx >= 1)
                        mp_x = 0.5 * (float(t1[0]) + float(t2[0]))
                        mp_y = 0.5 * (float(t1[1]) + float(t2[1]))
                        d_mp = float(np.hypot(float(base_pos[0]) - mp_x, float(base_pos[1]) - mp_y))
                        r_stone_dense += 2.0 * float(np.exp(-(d_mp / 0.35))) * gate_factor

        # 4. Ankle roll guard (Bumi ankle_roll limit is tight: +-0.17 rad)
        r_ankle_roll = -2.0 * float(np.sum(self.data.qpos[7:28][self.ankle_roll_mj_idx] ** 2))

        # 4b. Stance foot-slip, normal/tangential impact force (official feet_impact), soft landing & swing flatness
        r_slip = 0.0
        r_impact = 0.0
        r_soft_landing = 0.0
        r_foot_clearance = 0.0
        fvel_6d = np.zeros(6, dtype=np.float64)
        for idx_f, bid, fpos in ((0, self.l_foot_body_id, lf_pos), (1, self.r_foot_body_id, rf_pos)):
            mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_BODY, bid, fvel_6d, 0)
            if contacts[idx_f]:
                r_slip -= 1.0 * ps * float(fvel_6d[3] * fvel_6d[3] + fvel_6d[4] * fvel_6d[4])
                # Official nohim_21dof_amp_cfg.py feet_impact: penalize excessive tangential braking/scraping impact
                if tang_forces[idx_f] > 1.2 * forces[idx_f] and forces[idx_f] > 20.0:
                    r_impact -= 4.0
                if in_stones_zone:
                    if forces[idx_f] > 260.0:
                        r_impact -= 0.004 * float(forces[idx_f] - 260.0)
                    if first_contact[idx_f]:
                        vz_down = max(0.0, -float(fvel_6d[5]))
                        r_soft_landing -= 0.8 * (vz_down * vz_down)
                else:
                    if forces[idx_f] > 210.0:
                        r_impact -= 0.015 * ps * float(forces[idx_f] - 210.0)
                    fq = self.data.xquat[bid]
                    f_roll, f_pitch = _quat_to_euler_rp(fq[0], fq[1], fq[2], fq[3])
                    r_foothold -= 3.0 * (f_roll * f_roll + f_pitch * f_pitch)
            elif in_stones_zone and is_moving_cmd:
                # Keep swinging sole flat & aligned along lane on stones (no flat sole_h cap!)
                fq = self.data.xquat[bid]
                f_roll, f_pitch = _quat_to_euler_rp(fq[0], fq[1], fq[2], fq[3])
                f_yaw = _quat_to_yaw(fq)
                r_foot_clearance -= 1.5 * (f_roll * f_roll + f_pitch * f_pitch) + 1.2 * (f_yaw * f_yaw)

        # 5. Regularization (v15: official joint_deviation_leg L1; drop arm-lock so 35% AMP governs natural arm swing)
        q_mj = self.data.qpos[7:28]
        r_posture = (
            -2.0 * float(q_mj[self.waist_yaw_mj_idx] ** 2)
            - 0.8 * float(np.sum(np.abs(q_mj[self.leg_dev_mj_idx] - self.default_qpos_mj[self.leg_dev_mj_idx])))
        )
        r_undesired = -8.0 if undesired_contact else 0.0
        r_act_rate = -0.02 * ps * float(np.sum((act_p - self.last_action_policy) ** 2))
        r_act_smooth = -0.006 * ps * float(np.sum((act_p - 2.0 * self.last_action_policy + self.prev2_action_policy) ** 2))
        r_energy = -5.0e-4 * ps * float(np.sum(np.abs(mean_tau * self.data.qvel[6:27])))
        qacc = (self.data.qvel[6:27] - self.prev_qvel_mj) / self.step_dt
        r_acc = -2.5e-7 * ps * float(np.sum(qacc * qacc))
        margin_low = np.maximum(0.0, (self.jnt_range_low + 0.04) - self.data.qpos[7:28])
        margin_high = np.maximum(0.0, self.data.qpos[7:28] - (self.jnt_range_high - 0.04))
        r_limits = -8.0 * float(np.sum(margin_low + margin_high))

        # v15: Dense stone shaping inside base_rew; wider crit_pen (-0.45) & stone_pen (-0.50) preserve gradient
        base_rew = (
            r_vx + r_vy + r_wz + r_flat + r_ang_vel_xy + r_height + r_survive + r_heading + r_idle
            + r_air + r_single + r_close + r_foothold + r_ankle_roll
            + r_slip + r_soft_landing + r_foot_clearance + r_stone_dense
            + r_posture + r_undesired + r_act_rate + r_act_smooth + r_energy + r_acc + r_limits
        )
        crit_pen = max(-0.45, float((r_stumble + r_overspeed + r_vz + r_impact + r_lean_guard) * self.step_dt))
        stone_pen_dt = max(-0.50, float(r_stone_pen * self.step_dt))
        task_reward = float(max(0.0, base_rew * self.step_dt) + crit_pen + stone_pen_dt + r_progress_capped + r_stone_pulse * self.step_dt)

        self.prev2_action_policy = self.last_action_policy.copy()
        self.last_action_policy = act_p.copy()
        self.ep_rew_sum += task_reward

        # Termination: virtual-pit lane NEVER dies from pit drop (BeamDojo Stage 1); real-pit lanes check base_z
        tilt = float(np.hypot(roll, pitch))
        fell_in_pit = in_stones_zone and (not is_virtual_pit) and (base_z < stone_ref_z + 0.16)
        off_lane = (self.current_lane.terrain_type != "flat") and (y_err > (self.current_lane.y_half_width + 0.25))
        terminated = bool(tilt > 0.80 or base_z_rel < 0.22 or fell_in_pit or off_lane or stalled or wrong_first_foot or not np.isfinite(base_z))
        if terminated:
            task_reward = -1.0

        reached_end = float(base_pos[0]) >= (self.current_lane.x_end - 0.3)
        truncated = bool(self.step_count >= self.max_episode_steps or reached_end)

        # Update histories
        a_frame = self._get_amp_obs_frame(contacts)
        self.policy_hist[:-1] = self.policy_hist[1:]
        self.policy_hist[-1] = p_frame
        self.amp_hist[:-1] = self.amp_hist[1:]
        self.amp_hist[-1] = a_frame

        pol_obs = np.concatenate([self.policy_hist.reshape(-1), hscan_pol, stone_la], axis=0).astype(np.float32)
        obs = {
            "policy": pol_obs,
            "critic": c_obs,
            "discriminator": self.amp_hist.copy(),
        }

        info: dict[str, Any] = {
            "time_out": truncated and not terminated,
            "vx": float(vel_yaw[0]),
            "base_z_rel": float(base_z_rel),
            "lane": self.current_lane.name,
            "progress": float(self.ep_progress),
            "difficulty": int(self.cur_difficulty),
            "pitch_deg": float(np.degrees(pitch)),
            "roll_deg": float(np.degrees(roll)),
            "stone0_err_cm": float(self.stone0_err_m * 100.0) if np.isfinite(self.stone0_err_m) else float("nan"),
        }

        if terminated or truncated:
            info["terminal_critic"] = c_obs.copy()
            info["terminal_amp"] = self.amp_hist.copy()
            info["ep_len"] = self.step_count
            info["ep_task_rew"] = self.ep_rew_sum
            info["ep_progress"] = self.ep_progress
            obs = self.reset()

        return obs, task_reward, terminated, truncated, info


def _worker_main(
    conn,
    xml_path: str,
    meta_path: str,
    motion_files: list[str],
    envs_per_worker: int,
    base_seed: int,
    stage: str,
    max_difficulty: int,
):
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    tmap = TerrainMap.load_json(Path(meta_path))

    motion_frames_list = []
    motion_joint_names = None
    motion_key_pos_names = None
    for mf in motion_files:
        with open(mf, "r", encoding="utf-8") as f:
            d = json.load(f)
        if motion_joint_names is None:
            motion_joint_names = d["JointNames"]
            motion_key_pos_names = d["KeyPosNames"]
        motion_frames_list.append(np.asarray(d["Frames"], dtype=np.float64))

    shared_model = mujoco.MjModel.from_xml_path(xml_path)
    shared_model.opt.timestep = 0.005

    envs = [
        SingleBumiParkourEnv(
            xml_path=xml_path,
            tmap=tmap,
            motion_frames_list=motion_frames_list,
            motion_joint_names=motion_joint_names,
            motion_key_pos_names=motion_key_pos_names,
            seed=base_seed + i,
            enable_noise=True,
            shared_model=shared_model,
            stage=stage,
            max_difficulty=max_difficulty,
        )
        for i in range(envs_per_worker)
    ]

    while True:
        cmd, payload = conn.recv()
        if cmd == "reset":
            outs = [e.reset() for e in envs]
            conn.send(
                (
                    np.stack([o["policy"] for o in outs], axis=0),
                    np.stack([o["critic"] for o in outs], axis=0),
                    np.stack([o["discriminator"] for o in outs], axis=0),
                )
            )
        elif cmd == "step":
            actions = payload
            pol_list, cri_list, amp_list = [], [], []
            rews = np.zeros(envs_per_worker, dtype=np.float32)
            dones = np.zeros(envs_per_worker, dtype=np.bool_)
            timeouts = np.zeros(envs_per_worker, dtype=np.bool_)
            term_local_ids, term_critics, term_amps, ep_stats = [], [], [], []
            for i, e in enumerate(envs):
                o, r, term, trunc, info = e.step(actions[i])
                pol_list.append(o["policy"])
                cri_list.append(o["critic"])
                amp_list.append(o["discriminator"])
                rews[i] = r
                done = term or trunc
                dones[i] = done
                timeouts[i] = info["time_out"]
                if done:
                    term_local_ids.append(i)
                    term_critics.append(info["terminal_critic"])
                    term_amps.append(info["terminal_amp"])
                    ep_stats.append((info["ep_len"], info["ep_task_rew"], info["ep_progress"], info["difficulty"]))
            conn.send(
                (
                    np.stack(pol_list, axis=0),
                    np.stack(cri_list, axis=0),
                    np.stack(amp_list, axis=0),
                    rews,
                    dones,
                    timeouts,
                    term_local_ids,
                    np.stack(term_critics, axis=0) if term_critics else None,
                    np.stack(term_amps, axis=0) if term_amps else None,
                    ep_stats,
                )
            )
        elif cmd == "close":
            conn.close()
            break


class MuJoCoBumiParkourVecEnv:
    """RSL-RL AmpOnPolicyRunner-compatible VecEnv for Bumi Terrain Parkour."""

    def __init__(
        self,
        num_workers: int = 4,
        envs_per_worker: int = 8,
        stage: str = "slope",
        max_difficulty: int = 2,
        motion_files: list[str] | None = None,
        device: str = "cuda",
        seed: int = 42,
        num_preload_transitions: int = 12000,
    ):
        import sys
        import torch
        from tensordict import TensorDict

        rsl_rl_path = str(ROOT / "repos/noetix_bumi_lab/rsl_rl")
        if rsl_rl_path not in sys.path:
            sys.path.insert(0, rsl_rl_path)
        from rsl_rl.utils.motion_loader import MotionLoaderBumi

        xml_path = ASSETS_DIR / "bumi_parkour_arena.xml"
        meta_path = ASSETS_DIR / "arena_meta.json"
        if not xml_path.exists() or not meta_path.exists():
            generate_arena_xml(xml_path, meta_path)

        self._torch = torch
        self._TensorDict = TensorDict
        self.device = torch.device(device)
        self.num_workers = num_workers
        self.envs_per_worker = envs_per_worker
        self.num_envs = num_workers * envs_per_worker
        self.num_actions = 21
        self.step_dt = 0.02
        self.max_episode_length = int(round(18.0 / self.step_dt))
        self.episode_length_buf = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.cfg = {"num_envs": self.num_envs, "step_dt": self.step_dt}
        self.unwrapped = self
        self.motion_files = motion_files or list(WALK_ONLY_MOTION_FILES)

        tmp_model = mujoco.MjModel.from_xml_path(str(xml_path))
        sim_joint_names = [
            mujoco.mj_id2name(tmp_model, mujoco.mjtObj.mjOBJ_JOINT, i) for i in range(1, tmp_model.njnt)
        ]
        sim_body_names = [
            mujoco.mj_id2name(tmp_model, mujoco.mjtObj.mjOBJ_BODY, i) for i in range(1, tmp_model.nbody)
        ]
        del tmp_model

        self.motion_loader = MotionLoaderBumi(
            device=self.device,
            time_between_frames=self.step_dt,
            reference_observation_horizon=SingleBumiParkourEnv.AMP_HISTORY_LEN,
            num_preload_transitions=num_preload_transitions,
            motion_files=self.motion_files,
            sim_joint_names=sim_joint_names,
            sim_key_pos_names=sim_body_names,
        )

        ctx = mp.get_context("spawn")
        self._conns = []
        self._procs = []
        for w in range(num_workers):
            parent_conn, child_conn = ctx.Pipe()
            p = ctx.Process(
                target=_worker_main,
                args=(
                    child_conn,
                    str(xml_path),
                    str(meta_path),
                    self.motion_files,
                    envs_per_worker,
                    seed + w * 100,
                    stage,
                    max_difficulty,
                ),
                daemon=True,
            )
            p.start()
            child_conn.close()
            self._conns.append(parent_conn)
            self._procs.append(p)

        self._obs_td = self.reset()

    def _pack_obs(self, pol_np: np.ndarray, cri_np: np.ndarray, amp_np: np.ndarray):
        torch = self._torch
        return self._TensorDict(
            {
                "policy": torch.from_numpy(pol_np).to(self.device),
                "critic": torch.from_numpy(cri_np).to(self.device),
                "discriminator": torch.from_numpy(amp_np).to(self.device),
            },
            batch_size=[self.num_envs],
        )

    def reset(self):
        for c in self._conns:
            c.send(("reset", None))
        results = [c.recv() for c in self._conns]
        pol = np.concatenate([r[0] for r in results], axis=0)
        cri = np.concatenate([r[1] for r in results], axis=0)
        amp = np.concatenate([r[2] for r in results], axis=0)
        self.episode_length_buf.zero_()
        self._obs_td = self._pack_obs(pol, cri, amp)
        return self._obs_td

    def get_observations(self):
        return self._obs_td

    def step(self, actions):
        torch = self._torch
        act_np = actions.detach().cpu().numpy().astype(np.float32)
        for w, c in enumerate(self._conns):
            s = w * self.envs_per_worker
            c.send(("step", act_np[s : s + self.envs_per_worker]))

        results = [c.recv() for c in self._conns]
        pol = np.concatenate([r[0] for r in results], axis=0)
        cri = np.concatenate([r[1] for r in results], axis=0)
        amp = np.concatenate([r[2] for r in results], axis=0)
        rews = np.concatenate([r[3] for r in results], axis=0)
        dones = np.concatenate([r[4] for r in results], axis=0)
        timeouts = np.concatenate([r[5] for r in results], axis=0)

        term_ids, term_critics, term_amps, all_ep_stats = [], [], [], []
        for w, r in enumerate(results):
            offset = w * self.envs_per_worker
            for lid in r[6]:
                term_ids.append(offset + lid)
            if r[7] is not None:
                term_critics.append(r[7])
                term_amps.append(r[8])
            all_ep_stats.extend(r[9])

        self._obs_td = self._pack_obs(pol, cri, amp)
        rew_t = torch.from_numpy(rews).to(self.device)
        done_t = torch.from_numpy(dones.astype(np.int64)).to(self.device)
        timeout_t = torch.from_numpy(timeouts).to(self.device)

        self.episode_length_buf += 1
        if term_ids:
            t_ids = torch.tensor(term_ids, dtype=torch.long, device=self.device)
            self.episode_length_buf[t_ids] = 0
            t_cri = torch.from_numpy(np.concatenate(term_critics, axis=0)).to(self.device)
            t_amp = torch.from_numpy(np.concatenate(term_amps, axis=0)).to(self.device)
        else:
            t_ids = torch.zeros(0, dtype=torch.long, device=self.device)
            t_cri = torch.zeros((0, SingleBumiParkourEnv.CRITIC_OBS_DIM), dtype=torch.float32, device=self.device)
            t_amp = torch.zeros(
                (0, SingleBumiParkourEnv.AMP_HISTORY_LEN, SingleBumiParkourEnv.AMP_OBS_DIM),
                dtype=torch.float32,
                device=self.device,
            )

        log_dict = {}
        if all_ep_stats:
            log_dict["ep_progress_m"] = float(np.mean([s[2] for s in all_ep_stats]))
            log_dict["ep_difficulty"] = float(np.mean([s[3] for s in all_ep_stats]))
            log_dict["ep_task_rew"] = float(np.mean([s[1] for s in all_ep_stats]))

        extras = {
            "time_outs": timeout_t,
            "terminal_observations": {
                "env_ids": t_ids,
                "critic": t_cri,
                "amp": t_amp,
            },
            "log": log_dict,
        }
        return self._obs_td, rew_t, done_t, extras

    def close(self):
        for c in self._conns:
            try:
                c.send(("close", None))
            except Exception:
                pass
        for p in self._procs:
            p.join(timeout=3.0)
            if p.is_alive():
                p.terminate()
