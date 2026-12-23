"""Diagnose flat_base startup trip and 12cm stairs_med downstairs instability."""
from __future__ import annotations

import json
import sys
from pathlib import Path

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


def diag(ckpt_path: str) -> None:
    tmap = TerrainMap.load_json(ASSETS_DIR / "arena_meta.json")
    d = json.load(open(WALK_ONLY_MOTION_FILES[0], "r", encoding="utf-8"))
    env = SingleBumiParkourEnv(
        str(ASSETS_DIR / "bumi_parkour_arena.xml"),
        tmap,
        [np.asarray(d["Frames"], dtype=np.float64)],
        d["JointNames"],
        d["KeyPosNames"],
        stage="stairs",
        max_difficulty=2,
        enable_noise=False,
    )
    policy, dev = load_policy(ckpt_path, "cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== DIAG {ckpt_path} ===")

    # 1. Flat base trace (startup 0..120 steps + fall moment)
    for ln in ("flat_base", "stairs_med"):
        cmd_vx = RECOMMENDED_LANE_CMD_VX[ln]
        obs = env.reset(fixed_cmd=np.array([cmd_vx, 0.0, 0.0]), forced_lane=ln, force_default=True)
        hist = []
        for s in range(1, 1201):
            td = TensorDict(
                {"policy": torch.from_numpy(obs["policy"]).unsqueeze(0).to(dev)},
                batch_size=[1],
            )
            with torch.no_grad():
                act = policy.act_inference(td).squeeze(0).cpu().numpy()
            obs, rew, term, trunc, info = env.step(act)
            q = env.data.qpos[3:7]
            roll, pitch = _quat_to_euler_rp(q[0], q[1], q[2], q[3])
            bx, by, bz = env.data.qpos[0:3]
            vx, vy, vz = env.data.qvel[0:3]
            lf = env.data.xpos[env.l_foot_body_id]
            rf = env.data.xpos[env.r_foot_body_id]
            fz, c, u, fxy, rh = env._compute_contacts()
            rec = (
                s, bx, bz, info["base_z_rel"], vx, vz,
                roll * 57.3, pitch * 57.3,
                lf[2] - 0.04, rf[2] - 0.04,
                int(c[0]), int(c[1]), int(rh[0] or rh[1]),
                float(env.cmd[0]),
            )
            hist.append(rec)
            if term or trunc:
                reason = "TRUNC" if trunc else (
                    f"TERM(tilt={np.hypot(roll, pitch):.2f}, zrel={info['base_z_rel']:.2f}, "
                    f"stall={env.stall_steps}, y={by - env.current_lane.y_center:.2f})"
                )
                print(f"[{ln}] end s={s} prog={info['progress']:.2f}m {reason}")
                if ln == "flat_base":
                    print("  startup (every 10 steps, 0..100):")
                    for r in hist[:100:10]:
                        print(f"    s={r[0]:3d} x={r[1]:.2f} zrel={r[3]:.3f} vx={r[4]:.2f} vz={r[5]:+.2f} r={r[6]:+5.1f} p={r[7]:+5.1f} lz={r[8]:.3f} rz={r[9]:.3f} c={r[10]}{r[11]}")
                if term:
                    print("  last 12 steps before fall:")
                    for r in hist[-12:]:
                        print(f"    s={r[0]:3d} x={r[1]:.2f} zrel={r[3]:.3f} vx={r[4]:.2f} vz={r[5]:+.2f} r={r[6]:+5.1f} p={r[7]:+5.1f} lz={r[8]:.3f} rz={r[9]:.3f} c={r[10]}{r[11]} rh={r[12]} cmd={r[13]:.2f}")
                break


if __name__ == "__main__":
    for p in sys.argv[1:]:
        diag(p)
