"""Quantitative Evaluation & Keyframe Rendering for Noetix Bumi Terrain Parkour Policies."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
RSL_RL_PATH = str(ROOT / "repos/noetix_bumi_lab/rsl_rl")
if RSL_RL_PATH not in sys.path:
    sys.path.insert(0, RSL_RL_PATH)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bumi_sim.terrain_parkour.parkour_env import SingleBumiParkourEnv, WALK_ONLY_MOTION_FILES
from bumi_sim.terrain_parkour.terrain_builder import ASSETS_DIR, PKG_DIR, TerrainMap, generate_arena_xml

LANE_PRESETS = {
    "stones": [
        "flat_base",
        "stones_l0_virtual",
        "stones_l1",
        "stones_l2",
        "stones_l3",
    ],
    "all": [
        "flat_base",
        "stones_l0_virtual",
        "stones_l1",
        "stones_l2",
        "stones_l3",
    ],
}

RECOMMENDED_LANE_CMD_VX = {
    "flat_base": 0.50,
    "stones_l0_virtual": 0.58,
    "stones_l1": 0.58,
    "stones_l2": 0.58,
    "stones_l3": 0.58,
}


def load_policy(ckpt_path: str, device: str = "cpu"):
    import torch
    from tensordict import TensorDict
    from rsl_rl.modules import ActorCritic

    dev = torch.device(device)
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
        init_noise_std=0.1,
    ).to(dev)
    ckpt = torch.load(ckpt_path, map_location=dev, weights_only=False)
    policy.load_state_dict(ckpt["model_state_dict"])
    policy.eval()
    return policy, dev


def eval_lane(
    env: SingleBumiParkourEnv,
    policy,
    dev,
    lane_name: str,
    cmd_vx: float = 0.70,
    max_steps: int = 700,
    trials: int = 3,
    render_frames: bool = False,
) -> tuple[dict, list[Image.Image]]:
    import torch
    from tensordict import TensorDict

    lane = env.tmap.lane_by_name[lane_name]
    target_dist = max(1.0, (lane.x_end - lane.spawn_xyz[0]) - 0.8)

    passes = 0
    progs = []
    vxs = []
    pitches = []
    roll_rmss = []
    s0_errs = []
    steps_list = []
    captured: list[Image.Image] = []
    renderer = mujoco.Renderer(env.model, height=360, width=540) if render_frames else None
    capture_steps = {100, 220, 340, 480}

    for t in range(trials):
        env.enable_noise = (t > 0)
        obs = env.reset(fixed_cmd=np.array([cmd_vx, 0.0, 0.0]), forced_lane=lane_name, force_default=(t == 0))
        ep_vx = []
        ep_pitch = []
        ep_roll = []
        last_s0_err = float("nan")
        best_prog = 0.0
        survived = True
        step_i = 0

        for step_i in range(1, max_steps + 1):
            obs_td = TensorDict({"policy": torch.from_numpy(obs["policy"]).unsqueeze(0).to(dev)}, batch_size=[1])
            with torch.no_grad():
                act = policy.act_inference(obs_td)[0].cpu().numpy()
            obs, _, term, trunc, info = env.step(act)
            ep_vx.append(info["vx"])
            if "pitch_deg" in info:
                ep_pitch.append(info["pitch_deg"])
                ep_roll.append(info["roll_deg"])
            if "stone0_err_cm" in info and np.isfinite(info["stone0_err_cm"]):
                last_s0_err = info["stone0_err_cm"]
            best_prog = max(best_prog, info["progress"])

            if renderer is not None and t == 0 and step_i in capture_steps:
                cam = mujoco.MjvCamera()
                cam.type = mujoco.mjtCamera.mjCAMERA_FREE
                cam.lookat[:] = [env.data.qpos[0] + 0.3, lane.y_center, env.data.qpos[2]]
                cam.distance = 2.6
                cam.azimuth = -125
                cam.elevation = -20
                renderer.update_scene(env.data, camera=cam)
                captured.append(Image.fromarray(renderer.render()))

            if term:
                survived = False
                break
            if trunc or best_prog >= target_dist:
                break

        passed = survived and (best_prog >= 0.70 * target_dist)
        if passed:
            passes += 1
        progs.append(best_prog)
        vxs.append(float(np.mean(ep_vx[30:])) if len(ep_vx) > 30 else float(np.mean(ep_vx)))
        if ep_pitch:
            pitches.append(float(np.mean(ep_pitch[30:])) if len(ep_pitch) > 30 else float(np.mean(ep_pitch)))
            arr_r = np.asarray(ep_roll[30:] if len(ep_roll) > 30 else ep_roll, dtype=np.float64)
            roll_rmss.append(float(np.sqrt(np.mean(arr_r * arr_r))))
        if np.isfinite(last_s0_err):
            s0_errs.append(last_s0_err)
        steps_list.append(step_i)

    if renderer is not None:
        renderer.close()

    res = {
        "lane": lane_name,
        "pass_rate": passes / trials,
        "passes": f"{passes}/{trials}",
        "mean_progress_m": float(np.mean(progs)),
        "target_m": float(target_dist),
        "mean_vx": float(np.mean(vxs)),
        "mean_pitch_deg": float(np.mean(pitches)) if pitches else float("nan"),
        "roll_rms_deg": float(np.mean(roll_rmss)) if roll_rmss else float("nan"),
        "stone0_err_cm": float(np.mean(s0_errs)) if s0_errs else float("nan"),
        "mean_steps": float(np.mean(steps_list)),
    }
    return res, captured


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--preset", type=str, default="stones", choices=list(LANE_PRESETS.keys()))
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--cmd-vx", type=float, default=0.0, help="<=0 uses slope-adaptive recommended speed per lane")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--render-lane", type=str, default="")
    parser.add_argument("--out-img", type=str, default="")
    args = parser.parse_args()

    xml_path = ASSETS_DIR / "bumi_parkour_arena.xml"
    meta_path = ASSETS_DIR / "arena_meta.json"
    if not xml_path.exists() or not meta_path.exists():
        generate_arena_xml(xml_path, meta_path)
    tmap = TerrainMap.load_json(meta_path)

    with open(WALK_ONLY_MOTION_FILES[0], "r", encoding="utf-8") as f:
        d = json.load(f)
    frames = np.asarray(d["Frames"], dtype=np.float64)

    env = SingleBumiParkourEnv(
        xml_path=str(xml_path),
        tmap=tmap,
        motion_frames_list=[frames],
        motion_joint_names=d["JointNames"],
        motion_key_pos_names=d["KeyPosNames"],
        seed=0,
        enable_noise=False,
        stage="flat",
    )
    policy, dev = load_policy(args.ckpt, device=args.device)

    cmd_label = "adaptive" if args.cmd_vx <= 0 else f"{args.cmd_vx:.2f} m/s"
    print(f"=== Evaluating {args.ckpt} (preset={args.preset}, cmd_vx={cmd_label}) ===")
    print(f"{'Lane':17s} | {'Cmd':4s} | {'Pass':4s} | {'Progress (m)':15s} | {'vx':6s} | {'Pitch':6s} | {'Roll':5s} | {'S1err':6s} | {'Steps':5s}")
    print("-" * 92)
    for ln in LANE_PRESETS[args.preset]:
        do_render = bool(args.render_lane and ln == args.render_lane)
        lane_cmd = RECOMMENDED_LANE_CMD_VX.get(ln, 0.55) if args.cmd_vx <= 0 else args.cmd_vx
        max_steps = int(min(1500, max(700, round(15.0 / max(0.25, lane_cmd) / 0.02))))
        r, imgs = eval_lane(env, policy, dev, ln, cmd_vx=lane_cmd, max_steps=max_steps, trials=args.trials, render_frames=do_render)
        s0_str = f"{r['stone0_err_cm']:4.1f}cm" if np.isfinite(r['stone0_err_cm']) else "  n/a "
        p_str = f"{r['mean_pitch_deg']:+5.1f}°" if np.isfinite(r['mean_pitch_deg']) else "  n/a "
        r_str = f"{r['roll_rms_deg']:4.1f}°" if np.isfinite(r['roll_rms_deg']) else " n/a "
        print(
            f"{r['lane']:17s} | {lane_cmd:4.2f} | {r['passes']:4s} | {r['mean_progress_m']:5.2f} / {r['target_m']:5.2f} m | "
            f"{r['mean_vx']:6.3f} | {p_str} | {r_str} | {s0_str} | {r['mean_steps']:5.0f}"
        )
        if imgs:
            w, h = imgs[0].size
            sheet = Image.new("RGB", (w * len(imgs), h), (18, 22, 28))
            draw = ImageDraw.Draw(sheet)
            for idx, im in enumerate(imgs):
                sheet.paste(im, (idx * w, 0))
                draw.text((idx * w + 12, 10), f"{ln} frame {idx+1}", fill=(255, 255, 255))
            out_p = Path(args.out_img) if args.out_img else (PKG_DIR / "outputs" / f"eval_{ln}.png")
            out_p.parent.mkdir(parents=True, exist_ok=True)
            sheet.save(out_p)
            print(f"  -> Saved keyframe sheet: {out_p}")


if __name__ == "__main__":
    main()
