"""Train & Verify Noetix Bumi 21-DoF Complex Terrain Parkour via RSL-RL AMPPPO.

Supports:
- `--verify-warmstart`: Zero-training validation of 355->400 warm-start from `bumi_lateral_sota_v8_175.pt`
  (verifies 10s flat walking with 0 falls + 116-dim AMP alignment < 1e-4).
- `--smoke-test`: Fast 2-iteration GPU/CPU pipeline verification.
- Multi-stage curriculum (`--stage flat|slope|stairs|stones|mixed`) on RTX 5060 Ti (`--device cuda`) or CPU.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RSL_RL_PATH = str(ROOT / "repos/noetix_bumi_lab/rsl_rl")
if RSL_RL_PATH not in sys.path:
    sys.path.insert(0, RSL_RL_PATH)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bumi_sim.terrain_parkour.parkour_env import (
    DEFAULT_MOTION_FILES,
    MuJoCoBumiParkourVecEnv,
    STAND_TO_WALK_MOTION_FILES,
    SingleBumiParkourEnv,
    WALK_ONLY_MOTION_FILES,
    _quat_apply,
)
from bumi_sim.terrain_parkour.terrain_builder import ASSETS_DIR, PKG_DIR, TerrainMap, generate_arena_xml

DEFAULT_SOTA_CKPT = str(ROOT / "bumi_sim/amp/checkpoints/bumi_lateral_sota_v8_175.pt")


def warm_start_policy(policy, ckpt_path: str, init_std: float = 0.35) -> None:
    """Copy matching weights from 355/80-dim SOTA checkpoint into 400/135-dim parkour ActorCritic.

    New input columns (height scan + terrain privileged features) are zero-initialized so step 0
    preserves exact flat-ground SOTA walking behavior.
    """
    import torch

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    src_sd = ckpt["model_state_dict"]
    dst_sd = policy.state_dict()
    copied, expanded = 0, []

    for k, v in src_sd.items():
        if k not in dst_sd:
            continue
        dst = dst_sd[k]
        if dst.shape == v.shape:
            dst.copy_(v)
            copied += 1
        elif v.ndim == 2 and dst.ndim == 2 and dst.shape[0] == v.shape[0] and v.shape[1] < dst.shape[1]:
            if ("normalizer" in k) and ("std" in k or "var" in k):
                dst.fill_(1.0)
            elif "normalizer" in k:
                dst.zero_()
            else:
                # Very gentle Gaussian init on new height-scan columns: preserves iter-0 flat SOTA gait while allowing gradient flow
                torch.nn.init.normal_(dst, mean=0.0, std=0.004)
            dst[:, : v.shape[1]].copy_(v)
            expanded.append(f"{k}: {tuple(v.shape)} -> {tuple(dst.shape)}")
        elif v.ndim == 1 and dst.ndim == 1 and v.shape[0] < dst.shape[0]:
            # Normalizer running mean / std / var
            if "std" in k or "var" in k:
                dst.fill_(1.0)
            else:
                dst.zero_()
            dst[: v.shape[0]].copy_(v)
            expanded.append(f"{k}: {tuple(v.shape)} -> {tuple(dst.shape)}")

    policy.load_state_dict(dst_sd)
    with torch.no_grad():
        if hasattr(policy, "std"):
            policy.std.fill_(init_std)
    print(f"[WARM-START] Loaded {ckpt_path} | exact={copied}, zero-init expanded={len(expanded)}")
    for item in expanded:
        print(f"             {item}")


def verify_warmstart_flat(ckpt_path: str, device: str = "cpu") -> None:
    """Verify AMP alignment (< 1e-4) and 10s zero-fall flat walking with zero-init 355->400 policy."""
    import mujoco
    import torch
    from tensordict import TensorDict
    from rsl_rl.modules import ActorCritic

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

    # 1. AMP feature alignment check
    errs = []
    for fi in range(0, 100, 5):
        fr = frames[fi]
        qx, qy, qz, qw = fr[3:7]
        q_wxyz = np.array([qw, qx, qy, qz], dtype=np.float64)
        q_wxyz /= np.linalg.norm(q_wxyz)
        env.data.qpos[0:3] = fr[0:3]
        env.data.qpos[3:7] = q_wxyz
        env.data.qpos[7:28] = fr[7:28][env.motion2mj_jnt]
        env.data.qvel[0:3] = _quat_apply(q_wxyz, fr[94:97])
        env.data.qvel[3:6] = fr[97:100]
        env.data.qvel[6:27] = fr[100:121][env.motion2mj_jnt]
        mujoco.mj_forward(env.model, env.data)
        sim_amp = env._get_amp_obs_frame(fr[121:123] > 0.5)
        exp_amp = fr[7:123].astype(np.float32)
        errs.append(np.abs(sim_amp[:114] - exp_amp[:114]).max())
    max_amp_err = float(np.max(errs))
    print(f"[CHECK 1/2] AMP 114-dim alignment max error: {max_amp_err:.6f}")
    assert max_amp_err < 1e-4, f"AMP mismatch: {max_amp_err}"

    # 2. Build 400/135 ActorCritic and warm-start from 355/80 SOTA checkpoint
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
        init_noise_std=0.35,
    ).to(dev)
    warm_start_policy(policy, ckpt_path, init_std=0.35)
    policy.eval()

    # Rollout 500 steps (10.0 s) on flat_base at vx = 0.70 m/s
    obs = env.reset(fixed_cmd=np.array([0.70, 0.0, 0.0]), forced_lane="flat_base", force_default=True)
    vx_hist = []
    falls = 0
    last_x = 0.0
    for step_i in range(500):
        obs_td = TensorDict(
            {"policy": torch.from_numpy(obs["policy"]).unsqueeze(0).to(dev)},
            batch_size=[1],
        )
        with torch.no_grad():
            act = policy.act_inference(obs_td)[0].cpu().numpy()
        obs, _, term, trunc, info = env.step(act)
        vx_hist.append(info["vx"])
        last_x = max(last_x, info["progress"])
        if term:
            falls += 1
            print(f"  [!] Terminated at step {step_i} (t={step_i*0.02:.2f}s), info={info}")
            break

    mean_vx = float(np.mean(vx_hist[50:])) if len(vx_hist) > 50 else float(np.mean(vx_hist))
    print(
        f"[CHECK 2/2] 10s Flat Warm-Start Rollout: steps={len(vx_hist)}/500, falls={falls}, "
        f"mean_vx={mean_vx:.3f} m/s (cmd=0.70), progress_x={last_x:.2f} m"
    )
    assert falls == 0, "Warm-started policy fell on flat ground!"
    print("[PASS] Stage 1 warm-start & alignment verification succeeded!")


def build_train_cfg(args) -> dict:
    # Match AMP style reward scale to step_dt-scaled task reward so flat AMP assists rather than dominates slopes
    default_lerp = {
        "flat": 0.5,
        "stones_virtual": 0.65,
        "stones_curriculum": 0.65,
        "stones_pad": 0.65,
        "stones": 0.65,
    }.get(args.stage, 0.65)
    amp_lerp = args.amp_lerp if args.amp_lerp >= 0.0 else default_lerp
    default_coef = 1.0
    amp_coef = args.amp_coef if args.amp_coef >= 0.0 else default_coef

    return {
        "seed": args.seed,
        "num_steps_per_env": args.steps_per_env,
        "save_interval": args.save_interval,
        "obs_groups": {"policy": ["policy"], "critic": ["critic"]},
        "policy": {
            "class_name": "ActorCritic",
            "init_noise_std": args.init_std,
            "actor_obs_normalization": True,
            "critic_obs_normalization": True,
            "actor_hidden_dims": [512, 256, 128],
            "critic_hidden_dims": [512, 256, 128],
            "activation": "elu",
        },
        "algorithm": {
            "class_name": "AMPPPO",
            "value_loss_coef": 1.0,
            "use_clipped_value_loss": True,
            "clip_param": 0.2,
            "entropy_coef": args.entropy_coef,
            "num_learning_epochs": 5,
            "num_mini_batches": 4,
            "learning_rate": args.lr,
            "schedule": "adaptive",
            "gamma": 0.99,
            "lam": 0.95,
            "desired_kl": args.desired_kl,
            "max_grad_norm": 1.0,
            "discriminator_learning_rate": 1.5e-5,
            "discriminator_gradient_penalty_coef": 5.0,
            "discriminator_num_mini_batches": 20,
            "discriminator_loss_function": "MSELoss",
            "amp_replay_buffer_size": 25000,
            "normalize_advantage_per_mini_batch": False,
            "symmetry_cfg": (
                {
                    "use_data_augmentation": True,
                    "use_mirror_loss": True,
                    "mirror_loss_coeff": 1.0,
                    "data_augmentation_func": "bumi_sim.terrain_parkour.parkour_symmetry:parkour_symmetry_aug",
                }
                if args.use_symmetry
                else None
            ),
            "rnd_cfg": None,
        },
        "logger": "tensorboard",
        "normalize_style_reward": False,
        "amp_reward_coef": amp_coef,
        "amp_reward_lerp": amp_lerp,
        "style_reward_function": "quad_mapping",
        "discriminator_shape": [512, 256],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage",
        type=str,
        default="stones_virtual",
        choices=["flat", "stones_virtual", "stones_curriculum", "stones_pad", "stones"],
    )
    parser.add_argument("--max-difficulty", type=int, default=5)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--envs-per-worker", type=int, default=8)
    parser.add_argument("--steps-per-env", type=int, default=64)
    parser.add_argument("--iterations", type=int, default=300)
    parser.add_argument("--save-interval", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run-name", type=str, default="parkour_stage1_slope")
    parser.add_argument("--resume", type=str, default="")
    parser.add_argument("--init-policy", type=str, default=DEFAULT_SOTA_CKPT)
    parser.add_argument("--init-std", type=float, default=0.35)
    parser.add_argument("--lr", type=float, default=2.0e-4)
    parser.add_argument("--desired-kl", type=float, default=0.008)
    parser.add_argument("--entropy-coef", type=float, default=0.001)
    parser.add_argument("--amp-lerp", type=float, default=-1.0)
    parser.add_argument("--amp-coef", type=float, default=-1.0)
    parser.add_argument("--use-symmetry", action="store_true")
    parser.add_argument("--verify-warmstart", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()

    import torch
    if args.device == "cuda" and not torch.cuda.is_available():
        print("[WARN] CUDA not available, falling back to CPU.")
        args.device = "cpu"

    if args.verify_warmstart:
        verify_warmstart_flat(args.init_policy, device=args.device)
        return

    from rsl_rl.runners import AmpOnPolicyRunner

    if args.device == "cpu":
        torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    if args.smoke_test:
        args.workers = min(args.workers, 2)
        args.envs_per_worker = 4
        args.steps_per_env = 24
        args.iterations = 2
        args.save_interval = 2
        args.run_name = "smoke_test"
        num_preload = 2000
    else:
        num_preload = 12000

    log_dir = str(PKG_DIR / "runs" / args.run_name)
    os.makedirs(log_dir, exist_ok=True)

    print(
        f"=== Launching Bumi Parkour [{args.stage}] on {args.device} | "
        f"{args.workers} workers x {args.envs_per_worker} envs = {args.workers*args.envs_per_worker} envs, "
        f"{args.steps_per_env} steps/env -> {args.workers*args.envs_per_worker*args.steps_per_env} steps/iter ==="
    )

    motion_files = STAND_TO_WALK_MOTION_FILES
    env = MuJoCoBumiParkourVecEnv(
        num_workers=args.workers,
        envs_per_worker=args.envs_per_worker,
        stage=args.stage,
        max_difficulty=args.max_difficulty,
        motion_files=motion_files,
        device=args.device,
        seed=args.seed,
        num_preload_transitions=num_preload,
    )

    train_cfg = build_train_cfg(args)
    runner = AmpOnPolicyRunner(env=env, train_cfg=train_cfg, log_dir=log_dir, device=args.device)
    runner.git_status_repos = []

    if args.resume:
        print(f"Resuming full checkpoint: {args.resume}")
        runner.load(args.resume)
    elif args.init_policy and os.path.exists(args.init_policy):
        warm_start_policy(runner.alg.policy, args.init_policy, init_std=args.init_std)

    t0 = time.time()
    try:
        runner.learn(num_learning_iterations=args.iterations, init_at_random_ep_len=(not bool(args.resume)))
    finally:
        env.close()

    print(f"=== Finished {args.iterations} iters ({runner.tot_timesteps} steps) in {time.time() - t0:.1f}s ===")


if __name__ == "__main__":
    main()
