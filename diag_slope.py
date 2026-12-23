"""Quick failure-mode diagnostic for Bumi slope policies."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from tensordict import TensorDict

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "repos/noetix_bumi_lab/rsl_rl"))

from bumi_sim.terrain_parkour.eval_parkour import RECOMMENDED_LANE_CMD_VX, load_policy
from bumi_sim.terrain_parkour.parkour_env import SingleBumiParkourEnv, WALK_ONLY_MOTION_FILES, _quat_to_euler_rp
from bumi_sim.terrain_parkour.terrain_builder import ASSETS_DIR, TerrainMap


def main():
    ckpt = sys.argv[1]
    tmap = TerrainMap.load_json(ASSETS_DIR / "arena_meta.json")
    with open(WALK_ONLY_MOTION_FILES[0], "r", encoding="utf-8") as f:
        d = json.load(f)
    env = SingleBumiParkourEnv(
        str(ASSETS_DIR / "bumi_parkour_arena.xml"),
        tmap,
        [np.asarray(d["Frames"], dtype=np.float64)],
        d["JointNames"],
        d["KeyPosNames"],
        seed=0,
        enable_noise=False,
        stage="slope",
    )
    pol, dev = load_policy(ckpt, "cuda")
    w0 = pol.actor[0].weight.detach().cpu().numpy()
    print(f"Actor W0 norm: proprio(0:355)={np.linalg.norm(w0[:, :355]):.3f}, hscan(355:400)={np.linalg.norm(w0[:, 355:]):.3f}")
    lap = env.mj_joint_names.index("l_ankle_pitch_joint")
    rap = env.mj_joint_names.index("r_ankle_pitch_joint")
    lkp = env.mj_joint_names.index("l_knee_pitch_joint")
    rkp = env.mj_joint_names.index("r_knee_pitch_joint")

    for ln in ["slope_easy", "slope_med", "slope_hard"]:
        lane = tmap.lane_by_name[ln]
        cmd = RECOMMENDED_LANE_CMD_VX[ln]
        obs = env.reset(fixed_cmd=np.array([cmd, 0.0, 0.0]), forced_lane=ln, force_default=True)
        for s in range(1, 1000):
            obs_td = TensorDict({"policy": torch.from_numpy(obs["policy"]).unsqueeze(0).to(dev)}, batch_size=[1])
            with torch.no_grad():
                act = pol.act_inference(obs_td)[0].cpu().numpy()
            qb = env.data.qpos.copy()
            stall_b = env.stall_steps
            obs, _, term, trunc, info = env.step(act)
            if term or trunc:
                ro, pi = _quat_to_euler_rp(*qb[3:7])
                tilt = np.degrees(np.hypot(ro, pi))
                z_rel = info["base_z_rel"]
                y_err = abs(float(qb[1]) - lane.y_center)
                reason = []
                if tilt > np.degrees(0.80):
                    reason.append(f"tilt={tilt:.1f}deg")
                if z_rel < 0.22:
                    reason.append(f"z_rel={z_rel:.3f}")
                if y_err > lane.y_half_width + 0.45:
                    reason.append(f"off_lane(y_err={y_err:.2f})")
                if stall_b >= 149:
                    reason.append(f"stalled({stall_b})")
                if not reason:
                    reason.append("other/tilt_post_step")
                print(
                    f"[{ln:10s}] end@{s:3d} ({'+'.join(reason)}) | x={qb[0]:.2f} (prog={info['ep_progress']:.2f}m) | "
                    f"roll={np.degrees(ro):+.1f} pitch={np.degrees(pi):+.1f}deg | z_rel={z_rel:.3f} | "
                    f"ankle_p=({np.degrees(qb[7+lap]):+.1f},{np.degrees(qb[7+rap]):+.1f}) knee_p=({np.degrees(qb[7+lkp]):+.1f},{np.degrees(qb[7+rkp]):+.1f}) | vx={info['vx']:.2f}"
                )
                break


if __name__ == "__main__":
    main()
