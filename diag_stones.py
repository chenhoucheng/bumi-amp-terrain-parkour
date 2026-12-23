"""Diagnostic rollout for stepping stones on Bumi Parkour policy."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from tensordict import TensorDict

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "repos/noetix_bumi_lab/rsl_rl"))
sys.path.insert(0, str(ROOT))

from rsl_rl.modules import ActorCritic
from bumi_sim.terrain_parkour.parkour_env import (
    SingleBumiParkourEnv,
    WALK_ONLY_MOTION_FILES,
    _quat_to_euler_rp,
    _quat_to_yaw,
)
from bumi_sim.terrain_parkour.terrain_builder import ASSETS_DIR, TerrainMap


def main():
    ckpt_path = sys.argv[1] if len(sys.argv) > 1 else "bumi_sim/terrain_parkour/runs/stage4_stones_v3_centered/model_1199.pt"
    tmap = TerrainMap.load_json(ASSETS_DIR / "arena_meta.json")
    with open(WALK_ONLY_MOTION_FILES[0], "r", encoding="utf-8") as f:
        d = json.load(f)
    frames = np.asarray(d["Frames"], dtype=np.float64)

    env = SingleBumiParkourEnv(
        xml_path=str(ASSETS_DIR / "bumi_parkour_arena.xml"),
        tmap=tmap,
        motion_frames_list=[frames],
        motion_joint_names=d["JointNames"],
        motion_key_pos_names=d["KeyPosNames"],
        seed=0,
        enable_noise=False,
        stage="stones",
    )

    dev = torch.device("cpu")
    dummy_obs = TensorDict(
        {
            "policy": torch.zeros((1, SingleBumiParkourEnv.POLICY_OBS_DIM), device=dev),
            "critic": torch.zeros((1, SingleBumiParkourEnv.CRITIC_OBS_DIM), device=dev),
        },
        batch_size=[1],
    )
    policy = ActorCritic(
        obs=dummy_obs,
        obs_groups={"policy": ["policy"], "critic": ["critic"]},
        num_actions=21,
        actor_obs_normalization=True,
        critic_obs_normalization=True,
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
        init_noise_std=0.35,
    ).to(dev)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    policy.load_state_dict(ckpt["model_state_dict"])
    policy.eval()

    for lname in ("stones_warmup", "stones_easy", "stones_med"):
        ln = tmap.lane_by_name[lname]
        print(f"\n=== LANE: {lname} (spawn={ln.spawn_xyz}, x=[{ln.x_start:.2f}, {ln.x_end:.2f}], stones={len(ln.stone_centers or [])}) ===")
        if ln.stone_centers:
            print("  First 5 stones:", [(round(s[0], 3), round(s[1], 3), round(s[2], 3)) for s in ln.stone_centers[:5]])
        obs = env.reset(fixed_cmd=np.array([0.38, 0.0, 0.0]), forced_lane=lname, force_default=True)
        for st in range(1, 601):
            obs_td = TensorDict({"policy": torch.from_numpy(obs["policy"]).unsqueeze(0)}, batch_size=[1])
            with torch.no_grad():
                act = policy.act_inference(obs_td)[0].cpu().numpy()
            # Capture pre-reset state by peeking before step resets if terminated
            obs_next, rew, term, trunc, info = env.step(act)
            if not term and not trunc:
                bp = env.data.qpos[0:3]
                q = env.data.qpos[3:7]
                roll, pitch = _quat_to_euler_rp(q[0], q[1], q[2], q[3])
                lf = env.data.xpos[env.l_foot_body_id]
                rf = env.data.xpos[env.r_foot_body_id]
                _, contacts, _, _, riser = env._compute_contacts()
                ov_l = env.scanner.sample_foot_overhang(tmap, lf, _quat_to_yaw(env.data.xquat[env.l_foot_body_id]))
                ov_r = env.scanner.sample_foot_overhang(tmap, rf, _quat_to_yaw(env.data.xquat[env.r_foot_body_id]))
                hscan = obs_next["policy"][-45:]
                if st % 15 == 0 or st <= 5 or (lf[2] - 0.04 < ln.spawn_xyz[2] - 0.05) or (rf[2] - 0.04 < ln.spawn_xyz[2] - 0.05):
                    print(
                        f"  st={st:3d} x={bp[0]:6.3f} y={bp[1]-ln.y_center:+6.3f} z={bp[2]:.3f} vx={info['vx']:+.2f} "
                        f"r={np.degrees(roll):+4.1f} p={np.degrees(pitch):+4.1f} "
                        f"L=({lf[0]:.2f},{lf[1]-ln.y_center:+.2f},{lf[2]-0.04:.2f},c={int(contacts[0])},ov={ov_l:.2f}) "
                        f"R=({rf[0]:.2f},{rf[1]-ln.y_center:+.2f},{rf[2]-0.04:.2f},c={int(contacts[1])},ov={ov_r:.2f}) "
                        f"hs=[{hscan.min():+.2f},{hscan.max():+.2f}] rew={rew:.3f}"
                    )
            else:
                # Re-diagnose termination reason from last printed state + info
                print(
                    f"  >>> END at st={st} term={term} trunc={trunc} prog={info['progress']:.3f}m "
                    f"vx={info['vx']:+.2f} base_z_rel={info['base_z_rel']:.3f} rew={rew:.3f}"
                )
                break
            obs = obs_next


if __name__ == "__main__":
    main()
