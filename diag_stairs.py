"""Diagnostic script to inspect exact riser bumps, downstairs balance, and ankle/torso stability."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import mujoco
import numpy as np
import torch
from tensordict import TensorDict

ROOT = Path(__file__).resolve().parents[2]
RSL_RL_PATH = str(ROOT / "repos/noetix_bumi_lab/rsl_rl")
if RSL_RL_PATH not in sys.path:
    sys.path.insert(0, RSL_RL_PATH)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bumi_sim.terrain_parkour.eval_parkour import RECOMMENDED_LANE_CMD_VX, load_policy
from bumi_sim.terrain_parkour.parkour_env import (
    SingleBumiParkourEnv,
    WALK_ONLY_MOTION_FILES,
    _quat_to_euler_rp,
)
from bumi_sim.terrain_parkour.terrain_builder import ASSETS_DIR, TerrainMap


def _stair_bounds(tmap: TerrainMap, lane_name: str) -> tuple[float, float, float, float]:
    up_boxes = [b for b in tmap.boxes if b.lane_name == lane_name and "_up_" in b.name]
    dn_boxes = [b for b in tmap.boxes if b.lane_name == lane_name and "_dn_" in b.name]
    up_x0 = min(b.cx - b.hx for b in up_boxes) - 0.1
    up_x1 = max(b.cx + b.hx for b in up_boxes) + 0.05
    dn_x0 = min(b.cx - b.hx for b in dn_boxes) - 0.15
    dn_x1 = max(b.cx + b.hx for b in dn_boxes) + 0.35
    return up_x0, up_x1, dn_x0, dn_x1


def inspect_ckpt(ckpt_path: str, lanes: list[str]) -> None:
    tmap = TerrainMap.load_json(ASSETS_DIR / "arena_meta.json")
    d = json.load(open(WALK_ONLY_MOTION_FILES[0], "r", encoding="utf-8"))
    env = SingleBumiParkourEnv(
        str(ASSETS_DIR / "bumi_parkour_arena.xml"),
        tmap,
        [np.asarray(d["Frames"], dtype=np.float64)],
        d["JointNames"],
        d["KeyPosNames"],
        stage="stairs",
        max_difficulty=1,
        enable_noise=False,
    )
    policy, dev = load_policy(ckpt_path, "cuda" if torch.cuda.is_available() else "cpu")

    for ln in lanes:
        up_x0, up_x1, dn_x0, dn_x1 = _stair_bounds(tmap, ln)
        cmd_vx = RECOMMENDED_LANE_CMD_VX[ln]
        obs = env.reset(fixed_cmd=np.array([cmd_vx, 0.0, 0.0]), forced_lane=ln, force_default=True)
        riser_hits_up = riser_hits_dn = 0
        up_ov_steps = dn_ov_steps = 0
        max_up_pitch = max_dn_pitch = max_dn_roll = 0.0
        min_dn_vz = 0.0
        max_dn_fn = 0.0
        dn_vxs: list[float] = []
        dn_roll_list: list[float] = []
        dn_pitch_list: list[float] = []
        dn_air_diffs: list[float] = []
        c_force = np.zeros(6, dtype=np.float64)

        for s in range(1, 1301):
            obs_td = TensorDict({"policy": torch.from_numpy(obs["policy"]).unsqueeze(0).to(dev)}, batch_size=[1])
            with torch.no_grad():
                act = policy.act_inference(obs_td)[0].cpu().numpy()
            obs, _, term, trunc, info = env.step(act)

            bx = float(env.data.qpos[0])
            vz = float(env.data.qvel[2])
            roll, pitch = _quat_to_euler_rp(*env.data.qpos[3:7])
            is_up = up_x0 <= bx <= up_x1
            is_dn = dn_x0 <= bx <= dn_x1

            hit_riser = False
            max_fn_step = 0.0
            for ci in range(env.data.ncon):
                con = env.data.contact[ci]
                g1, g2 = con.geom1, con.geom2
                g1_t = g1 in env.terrain_geom_ids
                g2_t = g2 in env.terrain_geom_ids
                if not (g1_t ^ g2_t):
                    continue
                other = g2 if g1_t else g1
                if other in env.l_foot_geoms or other in env.r_foot_geoms:
                    mujoco.mj_contactForce(env.model, env.data, ci, c_force)
                    fn = abs(c_force[0])
                    nz = abs(float(con.frame[2]))
                    max_fn_step = max(max_fn_step, fn)
                    if fn > 15.0 and nz < 0.5:
                        hit_riser = True

            if hit_riser:
                if is_up:
                    riser_hits_up += 1
                elif is_dn:
                    riser_hits_dn += 1

            ov_l, ov_r = float(obs["critic"][127]), float(obs["critic"][128])
            if is_up:
                max_up_pitch = max(max_up_pitch, abs(pitch) * 57.3)
                if max(ov_l, ov_r) > 0.25:
                    up_ov_steps += 1
            elif is_dn:
                min_dn_vz = min(min_dn_vz, vz)
                max_dn_fn = max(max_dn_fn, max_fn_step)
                max_dn_pitch = max(max_dn_pitch, abs(pitch) * 57.3)
                max_dn_roll = max(max_dn_roll, abs(roll) * 57.3)
                dn_roll_list.append(abs(roll) * 57.3)
                dn_pitch_list.append(abs(pitch) * 57.3)
                dn_vxs.append(float(info["vx"]))
                dn_air_diffs.append(abs(float(env.last_feet_air_time[0] - env.last_feet_air_time[1])))
                if max(ov_l, ov_r) > 0.25:
                    dn_ov_steps += 1

            if term or trunc:
                status = "FALL" if term else "PASS"
                mean_dvx = float(np.mean(dn_vxs)) if dn_vxs else 0.0
                max_dvx = float(np.max(dn_vxs)) if dn_vxs else 0.0
                mean_droll = float(np.mean(dn_roll_list)) if dn_roll_list else 0.0
                mean_dpitch = float(np.mean(dn_pitch_list)) if dn_pitch_list else 0.0
                mean_ad = float(np.mean(dn_air_diffs)) if dn_air_diffs else 0.0
                print(
                    f"{ln:12s} | {status} s={s:4d} prog={info['progress']:.2f}m | "
                    f"UP: hits={riser_hits_up:2d} ov>25%={up_ov_steps:3d} max|p|={max_up_pitch:4.1f}deg | "
                    f"DN: hits={riser_hits_dn:2d} ov>25%={dn_ov_steps:3d} "
                    f"min_vz={min_dn_vz:+.2f} maxFn={max_dn_fn:4.0f}N "
                    f"vx={mean_dvx:.2f}(max {max_dvx:.2f}) "
                    f"max|p|={max_dn_pitch:4.1f}(avg {mean_dpitch:.1f}) "
                    f"max|r|={max_dn_roll:4.1f}(avg {mean_droll:.1f})deg "
                    f"air_diff={mean_ad:.3f}s"
                )
                break


if __name__ == "__main__":
    inspect_ckpt(sys.argv[1], ["stairs_easy", "stairs_med"])
