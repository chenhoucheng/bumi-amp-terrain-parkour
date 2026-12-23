"""Record MP4 evaluation videos for Noetix Bumi Terrain Parkour policies using MuJoCo + ffmpeg."""
from __future__ import annotations

import argparse
import json
import subprocess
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

from bumi_sim.terrain_parkour.eval_parkour import RECOMMENDED_LANE_CMD_VX, load_policy
from bumi_sim.terrain_parkour.parkour_env import SingleBumiParkourEnv, WALK_ONLY_MOTION_FILES
from bumi_sim.terrain_parkour.terrain_builder import ASSETS_DIR, PKG_DIR, TerrainMap, generate_arena_xml


def record_lanes_mp4(
    ckpt_path: str,
    lanes: list[str],
    out_mp4: Path,
    cmd_vx: float = 0.70,
    max_steps_per_lane: int = 550,
    width: int = 960,
    height: int = 540,
    fps: int = 25,
    device: str = "cuda",
    show_scan: bool = True,
    continuous: bool = False,
    stop_x: float = 0.0,
) -> None:
    import torch
    from tensordict import TensorDict

    xml_path = ASSETS_DIR / "bumi_parkour_arena.xml"
    meta_path = ASSETS_DIR / "arena_meta.json"
    if not xml_path.exists() or not meta_path.exists():
        generate_arena_xml(xml_path, meta_path)
    tmap = TerrainMap.load_json(meta_path)

    with open(WALK_ONLY_MOTION_FILES[0], "r", encoding="utf-8") as f:
        d = json.load(f)
    frames_ref = np.asarray(d["Frames"], dtype=np.float64)

    env = SingleBumiParkourEnv(
        xml_path=str(xml_path),
        tmap=tmap,
        motion_frames_list=[frames_ref],
        motion_joint_names=d["JointNames"],
        motion_key_pos_names=d["KeyPosNames"],
        seed=0,
        enable_noise=False,
        episode_length_s=180.0 if continuous else 24.0,
        stage="flat",
    )
    policy, dev = load_policy(ckpt_path, device=device)

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg_cmd = [
        "ffmpeg",
        "-y",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-s", f"{width}x{height}",
        "-pix_fmt", "rgb24",
        "-r", str(fps),
        "-i", "-",
        "-an",
        "-vcodec", "libx264",
        "-pix_fmt", "yuv420p",
        "-preset", "fast",
        "-crf", "20",
        str(out_mp4),
    ]
    proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
    renderer = mujoco.Renderer(env.model, height=height, width=width)
    step_stride = max(1, int(round(50 / fps)))  # env is 50 Hz
    total_frames = 0

    try:
        run_lanes = ["combo_parkour"] if continuous else lanes
        for lane_name in run_lanes:
            lane = tmap.lane_by_name[lane_name]
            lane_cmd = RECOMMENDED_LANE_CMD_VX.get(lane_name, 0.55) if cmd_vx <= 0 else cmd_vx
            lane_max_steps = 8000 if continuous else max(max_steps_per_lane, int(min(1400, round(14.0 / max(0.25, lane_cmd) / 0.02))))
            obs = env.reset(fixed_cmd=np.array([lane_cmd, 0.0, 0.0]), forced_lane=lane_name, force_default=True)
            status = "RUNNING"
            for step_i in range(lane_max_steps):
                obs_td = TensorDict({"policy": torch.from_numpy(obs["policy"]).unsqueeze(0).to(dev)}, batch_size=[1])
                with torch.no_grad():
                    act = policy.act_inference(obs_td)[0].cpu().numpy()
                obs, _, term, trunc, info = env.step(act)
                if continuous and stop_x > 0.0 and float(env.data.qpos[0]) >= stop_x:
                    trunc = True

                if step_i % step_stride == 0:
                    cam = mujoco.MjvCamera()
                    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
                    bx, by, bz = float(env.data.qpos[0]), float(env.data.qpos[1]), float(env.data.qpos[2])
                    cam.lookat[:] = [bx + 0.35, lane.y_center, max(0.35, bz)]
                    cam.distance = 2.65
                    cam.azimuth = -125
                    cam.elevation = -18
                    renderer.update_scene(env.data, camera=cam)

                    if show_scan:
                        q_wxyz = env.data.qpos[3:7]
                        yaw = float(np.arctan2(2.0 * (q_wxyz[0] * q_wxyz[3] + q_wxyz[1] * q_wxyz[2]),
                                               1.0 - 2.0 * (q_wxyz[2] ** 2 + q_wxyz[3] ** 2)))
                        _, wz, wxy = env.scanner.scan_analytical(tmap, env.data.qpos[:3], yaw)
                        scn = renderer.scene
                        for k in range(len(wz)):
                            if scn.ngeom >= scn.maxgeom:
                                break
                            g = scn.geoms[scn.ngeom]
                            rgba = np.array([0.1, 0.95, 1.0, 0.85], dtype=np.float32) if wz[k] > 0.05 else np.array([1.0, 0.25, 0.25, 0.85], dtype=np.float32)
                            mujoco.mjv_initGeom(
                                g,
                                mujoco.mjtGeom.mjGEOM_SPHERE,
                                np.array([0.013, 0.0, 0.0], dtype=np.float64),
                                np.array([wxy[k, 0], wxy[k, 1], wz[k] + 0.014], dtype=np.float64),
                                np.eye(3, dtype=np.float64).reshape(-1),
                                rgba,
                            )
                            scn.ngeom += 1

                    im = Image.fromarray(renderer.render())
                    draw = ImageDraw.Draw(im)
                    draw.rectangle([12, 12, 520, 86], fill=(15, 20, 28))
                    if continuous:
                        seg_t, seg_d, _ = env._combo_segment_at_x(bx)
                        header = f"Continuous Straight Road | seg={seg_t} (d={seg_d}) | x={bx:5.2f}m"
                    else:
                        header = f"Lane: {lane_name} ({lane.notes})"
                    draw.text((22, 20), header, fill=(245, 248, 255))
                    draw.text(
                        (22, 42),
                        f"t={step_i*0.02:5.2f}s | vx={info['vx']:5.2f} (cmd {float(env.cmd[0]):.2f}) m/s | prog={info['progress']:5.2f} m",
                        fill=(140, 230, 255),
                    )
                    draw.text((22, 62), f"ckpt: {Path(ckpt_path).name} | status: {status}", fill=(210, 220, 230))
                    assert proc.stdin is not None
                    proc.stdin.write(np.asarray(im, dtype=np.uint8).tobytes())
                    total_frames += 1

                if term:
                    status = "FELL"
                    # Hold last frame briefly (0.5s)
                    for _ in range(fps // 2):
                        proc.stdin.write(np.asarray(im, dtype=np.uint8).tobytes())
                        total_frames += 1
                    break
                if trunc:
                    status = "DONE"
                    for _ in range(fps // 2):
                        proc.stdin.write(np.asarray(im, dtype=np.uint8).tobytes())
                        total_frames += 1
                    break
            print(f"[VIDEO] {lane_name:14s}: steps={step_i+1:3d}, prog={info['progress']:.2f}m, end={status}")
    finally:
        renderer.close()
        if proc.stdin is not None:
            proc.stdin.close()
        proc.wait()

    print(f"[VIDEO] Saved {out_mp4} ({total_frames} frames, {total_frames/fps:.1f}s @ {fps}fps)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--lanes", nargs="+", default=["flat_base", "slope_easy", "slope_med"])
    parser.add_argument("--out", type=str, default=str(PKG_DIR / "outputs/parkour_eval.mp4"))
    parser.add_argument("--cmd-vx", type=float, default=0.0, help="<=0 uses slope-adaptive recommended speed per lane")
    parser.add_argument("--max-steps", type=int, default=550)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--no-scan", action="store_true")
    parser.add_argument("--continuous", action="store_true", help="Single unbroken run on combo_parkour without resetting pose")
    parser.add_argument("--stop-x", type=float, default=0.0, help="Optional world X stop threshold for continuous mode")
    args = parser.parse_args()
    record_lanes_mp4(
        ckpt_path=args.ckpt,
        lanes=args.lanes,
        out_mp4=Path(args.out),
        cmd_vx=args.cmd_vx,
        max_steps_per_lane=args.max_steps,
        device=args.device,
        show_scan=(not args.no_scan),
        continuous=args.continuous,
        stop_x=args.stop_x,
    )
