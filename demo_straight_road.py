"""Continuous Single-Line Straight Road Parkour Demo for Noetix Bumi 21-DoF.

Builds one unbroken straight road along y = 0.0 m (z_base = 0.35 m):
  1. Flat Walking (3.0 m)
  2. Stepping Stones L1 (6 stones, 28x20 cm, dx=26 cm)
     -> Flat connector (1.8 m)
     -> Stepping Stones L2 (6 stones, 26x18 cm, dx=27 cm)
     -> Flat connector (1.8 m)
     -> Stepping Stones L3 (6 stones, 24x18 cm, dx=29 cm)
  3. Flat Transition (2.8 m)
  4. Three Slopes (exact arena specs, each 2.0 m up -> 1.4 m top -> 2.0 m down):
     - Slope Easy:  6 deg (rise 0.21 m)
     - Slope Med:  11 deg (rise 0.39 m)
     - Slope Hard: 15 deg (rise 0.54 m)
  5. Two Stairs (exact arena specs, each 6 steps up -> 1.4 m top -> 5 steps down, tread 30 cm):
     - Stairs Easy: 6 x  8 cm (rise 0.48 m)
     - Stairs Med:  6 x 12 cm (rise 0.72 m)
  6. Finish Flat (2.8 m)

Fixes MuJoCo background Z-fighting by updating the existing `ground` plane in-place
(instead of spawning a second overlapping plane at z = 0) and using uniform matte tiling.
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
RSL_RL_PATH = str(ROOT / "repos/noetix_bumi_lab/rsl_rl")
if RSL_RL_PATH not in sys.path:
    sys.path.insert(0, RSL_RL_PATH)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bumi_sim.terrain_parkour.height_scanner import HeightScanner
from bumi_sim.terrain_parkour.parkour_env import (
    SingleBumiParkourEnv,
    WALK_ONLY_MOTION_FILES,
    _quat_to_euler_rp,
    _quat_to_yaw,
)
from bumi_sim.terrain_parkour.terrain_builder import (
    ASSETS_DIR,
    MESHDIR_REL,
    OFFICIAL_BUMI_XML,
    PKG_DIR,
    BoxPrimitive,
    LaneSpec,
    TerrainMap,
    _make_flat_box,
)


def _make_slope_box(
    name: str,
    x0: float,
    x1: float,
    y_center: float,
    half_w: float,
    z0: float,
    z1: float,
    material: str,
    lane_name: str,
    thickness: float = 0.08,
) -> BoxPrimitive:
    """Create a Y-pitched ramp whose top surface passes exactly through (x0, z0) -> (x1, z1)."""
    run = x1 - x0
    rise = z1 - z0
    length = math.hypot(run, rise)
    pitch_y = -math.atan2(rise, run)
    hx = 0.5 * length
    hz = 0.5 * thickness
    cos_p = math.cos(pitch_y)
    sin_p = math.sin(pitch_y)
    x_mid = 0.5 * (x0 + x1)
    z_mid = 0.5 * (z0 + z1)
    cx = x_mid - hz * sin_p
    cz = z_mid - hz * cos_p
    return BoxPrimitive(
        name=name,
        cx=cx,
        cy=y_center,
        cz=cz,
        hx=hx,
        hy=half_w,
        hz=hz,
        pitch_y=pitch_y,
        material=material,
        kind="slope",
        lane_name=lane_name,
        top_z=max(z0, z1),
        collidable=True,
        in_tmap=True,
    )


def build_straight_road_map() -> tuple[TerrainMap, dict[str, Any]]:
    """Construct the complete single-line straight road along y = 0.0 m."""
    boxes: list[BoxPrimitive] = []
    lane_name = "straight_road"
    yc = 0.0
    half_w = 0.75
    z_base = 0.35

    segments: list[dict[str, Any]] = []
    stone_groups: list[dict[str, Any]] = []
    all_stones: list[list[float]] = []

    # 1. Start Flat Runway: [-0.30, 3.00]
    x_cur = 3.00
    boxes.append(_make_flat_box("sr_start_flat", -0.30, x_cur, yc, half_w, 0.0, z_base, "mat_platform", "platform", lane_name))
    segments.append({"name": "FLAT WALK", "type": "flat", "x0": -0.30, "x1": x_cur, "cmd_vx": 0.50, "policy": "stones"})

    # 2. Stepping Stones L1 -> L2 -> L3 with 1.8 m flat connectors
    stone_specs = [
        ("STONES L1", 0.28, 0.20, 0.05, 0.26, 6),
        ("STONES L2", 0.26, 0.18, 0.05, 0.27, 6),
        ("STONES L3", 0.24, 0.18, 0.06, 0.29, 6),
    ]
    x_switch_slope = 0.0
    for g_idx, (label, sl, sw, gap0, dx, n_st) in enumerate(stone_specs):
        hx, hy = 0.5 * sl, 0.5 * sw
        cx_st = x_cur + gap0 + hx
        grp_stones: list[list[float]] = []
        x_seg_start = x_cur
        for i in range(n_st):
            sign = 1.0 if (i % 2 == 0) else -1.0
            cy = yc + sign * 0.100
            mat = "mat_stone_a" if i % 2 == 0 else "mat_stone_b"
            boxes.append(
                _make_flat_box(
                    f"sr_g{g_idx+1}_s{i+1:02d}",
                    cx_st - hx,
                    cx_st + hx,
                    cy,
                    hy,
                    0.0,
                    z_base,
                    mat,
                    "stone",
                    lane_name,
                )
            )
            st_entry = [round(cx_st, 4), round(cy, 4), round(z_base, 4), sl, sw]
            grp_stones.append(st_entry)
            all_stones.append(st_entry)
            cx_st += dx

        x_plat_0 = grp_stones[-1][0] + hx + gap0
        conn_len = 2.80 if g_idx == len(stone_specs) - 1 else 1.80
        x_plat_1 = x_plat_0 + conn_len
        boxes.append(
            _make_flat_box(
                f"sr_conn_{g_idx+1}",
                x_plat_0,
                x_plat_1,
                yc,
                half_w,
                0.0,
                z_base,
                "mat_platform",
                "platform",
                lane_name,
            )
        )
        segments.append({"name": label, "type": "stones", "x0": x_seg_start, "x1": x_plat_0, "cmd_vx": 0.58, "policy": "stones"})
        stone_groups.append({"label": label, "x_activate": x_seg_start - 1.15, "x_end": x_plat_0 + 0.35, "stones": grp_stones})
        if g_idx < len(stone_specs) - 1:
            segments.append({"name": "FLAT CONNECTOR", "type": "flat", "x0": x_plat_0, "x1": x_plat_1, "cmd_vx": 0.52, "policy": "stones"})
        else:
            x_switch_slope = x_plat_0 + 1.40  # midpoint of 2.8m flat transition deck
            segments.append({"name": "FLAT TRANSITION", "type": "flat", "x0": x_plat_0, "x1": x_switch_slope, "cmd_vx": 0.50, "policy": "stones"})
            segments.append({"name": "SLOPE APPROACH", "type": "flat", "x0": x_switch_slope, "x1": x_plat_1, "cmd_vx": 0.42, "policy": "slope"})
        x_cur = x_plat_1

    # 3. Three Slopes: Easy (6 deg), Med (11 deg), Hard (15 deg)
    #    Each: 2.0 m up -> 1.4 m top flat -> 2.0 m down -> 1.8 m flat connector (2.4 m after last slope)
    slope_specs = [
        ("slope_easy", "SLOPE EASY (6 deg)", 6.0, "mat_slope_easy", 0.45, 0.38, 0.38, 1.80),
        ("slope_med",  "SLOPE MED (11 deg)", 11.0, "mat_slope_med", 0.42, 0.35, 0.34, 1.80),
        ("slope_hard", "SLOPE HARD (15 deg)", 15.0, "mat_slope_hard", 0.40, 0.32, 0.32, 2.40),
    ]
    x_switch_stairs = 0.0
    slope_run = 2.00
    slope_top_len = 1.40
    for s_idx, (sname, slabel, sdeg, smat, vx_up, vx_top, vx_dn, flat_after) in enumerate(slope_specs):
        rise = slope_run * math.tan(math.radians(sdeg))
        z_top = z_base + rise
        x_up_0 = x_cur
        x_up_1 = x_up_0 + slope_run
        x_top_1 = x_up_1 + slope_top_len
        x_dn_1 = x_top_1 + slope_run
        x_flat_1 = x_dn_1 + flat_after

        boxes.append(_make_slope_box(f"sr_{sname}_up", x_up_0, x_up_1, yc, half_w, z_base, z_top, smat, lane_name))
        boxes.append(_make_flat_box(f"sr_{sname}_top", x_up_1, x_top_1, yc, half_w, 0.0, z_top, "mat_platform", "platform", lane_name))
        boxes.append(_make_slope_box(f"sr_{sname}_dn", x_top_1, x_dn_1, yc, half_w, z_top, z_base, smat, lane_name))
        boxes.append(_make_flat_box(f"sr_{sname}_after", x_dn_1, x_flat_1, yc, half_w, 0.0, z_base, "mat_platform", "platform", lane_name))

        segments.append({"name": f"UP {slabel}", "type": "slope", "x0": x_up_0, "x1": x_up_1, "cmd_vx": vx_up, "policy": "slope"})
        segments.append({"name": f"{slabel} TOP", "type": "flat", "x0": x_up_1, "x1": x_top_1, "cmd_vx": vx_top, "policy": "slope"})
        segments.append({"name": f"DOWN {slabel}", "type": "slope", "x0": x_top_1, "x1": x_dn_1, "cmd_vx": vx_dn, "policy": "slope"})
        if s_idx < len(slope_specs) - 1:
            segments.append({"name": "FLAT CONNECTOR", "type": "flat", "x0": x_dn_1, "x1": x_flat_1, "cmd_vx": 0.42, "policy": "slope"})
        else:
            x_switch_stairs = x_dn_1 + 1.00
            segments.append({"name": "SLOPE EXIT FLAT", "type": "flat", "x0": x_dn_1, "x1": x_switch_stairs, "cmd_vx": 0.38, "policy": "slope"})
            segments.append({"name": "STAIRS APPROACH", "type": "flat", "x0": x_switch_stairs, "x1": x_flat_1, "cmd_vx": 0.36, "policy": "stairs"})
        x_cur = x_flat_1

    # 4. Two Stairs: Easy (6 x 8 cm, tread 30 cm) and Med (6 x 12 cm, tread 30 cm)
    stair_specs = [
        ("stairs_easy", "STAIRS EASY (6x8cm)",  6, 0.08, 0.30, 1.40, 0.34, 0.25, 0.23, 2.00),
        ("stairs_med",  "STAIRS MED (6x12cm)",  6, 0.12, 0.30, 1.40, 0.32, 0.24, 0.22, 2.80),
    ]
    for st_idx, (st_name, st_label, n_steps, step_h, tread, top_len, vx_up, vx_top, vx_dn, flat_after) in enumerate(stair_specs):
        x_st_up_0 = x_cur
        for k in range(n_steps):
            z_t = z_base + (k + 1) * step_h
            boxes.append(
                _make_flat_box(
                    f"sr_{st_name}_up_{k+1}",
                    x_cur,
                    x_cur + tread,
                    yc,
                    half_w,
                    0.0,
                    z_t,
                    "mat_stair_a" if k % 2 == 0 else "mat_stair_b",
                    "stair",
                    lane_name,
                )
            )
            x_cur += tread
        z_stair_top = z_base + n_steps * step_h
        x_st_top_0 = x_cur
        x_st_top_1 = x_cur + top_len
        boxes.append(_make_flat_box(f"sr_{st_name}_top", x_st_top_0, x_st_top_1, yc, half_w, 0.0, z_stair_top, "mat_platform", "platform", lane_name))
        x_cur = x_st_top_1
        x_st_dn_0 = x_cur
        for k in range(n_steps - 1):
            z_t = z_stair_top - (k + 1) * step_h
            boxes.append(
                _make_flat_box(
                    f"sr_{st_name}_dn_{k+1}",
                    x_cur,
                    x_cur + tread,
                    yc,
                    half_w,
                    0.0,
                    z_t,
                    "mat_stair_a" if k % 2 == 0 else "mat_stair_b",
                    "stair",
                    lane_name,
                )
            )
            x_cur += tread
        x_st_dn_1 = x_cur
        x_after_1 = x_cur + flat_after
        is_last = (st_idx == len(stair_specs) - 1)
        boxes.append(
            _make_flat_box(
                f"sr_{st_name}_after",
                x_st_dn_1,
                x_after_1,
                yc,
                half_w,
                0.0,
                z_base,
                "mat_finish" if is_last else "mat_platform",
                "platform",
                lane_name,
            )
        )
        segments.append({"name": f"UP {st_label}", "type": "stairs", "x0": x_st_up_0, "x1": x_st_top_0, "cmd_vx": vx_up, "policy": "stairs"})
        segments.append({"name": f"{st_label} TOP", "type": "flat", "x0": x_st_top_0, "x1": x_st_top_1, "cmd_vx": vx_top, "policy": "stairs"})
        segments.append({"name": f"DOWN {st_label}", "type": "stairs", "x0": x_st_dn_0, "x1": x_st_dn_1, "cmd_vx": vx_dn, "policy": "stairs"})
        if not is_last:
            segments.append({"name": "STAIRS CONNECTOR", "type": "flat", "x0": x_st_dn_1, "x1": x_after_1, "cmd_vx": 0.34, "policy": "stairs"})
        else:
            segments.append({"name": "FINISH RUNWAY", "type": "flat", "x0": x_st_dn_1, "x1": x_after_1, "cmd_vx": 0.42, "policy": "stairs"})
        x_cur = x_after_1

    x_finish_end = x_cur
    lane = LaneSpec(
        name=lane_name,
        terrain_type="stones",
        difficulty=3,
        y_center=yc,
        y_half_width=half_w,
        spawn_xyz=[0.25, yc, z_base],
        x_start=0.25,
        x_end=round(x_finish_end, 3),
        use_raw_base_height=True,
        is_virtual_pit=False,
        stone_centers=all_stones,
        notes="Continuous Straight Road: Flat -> L1..L3 Stones -> 6/11/15 deg Slopes -> 8/12 cm Stairs",
    )
    dummy_flat = LaneSpec(
        name="flat_base",
        terrain_type="flat",
        difficulty=0,
        y_center=-3.0,
        y_half_width=0.75,
        spawn_xyz=[0.25, -3.0, 0.0],
        x_start=0.0,
        x_end=12.0,
        use_raw_base_height=False,
        is_virtual_pit=False,
        notes="Dummy flat_base for env init",
    )
    tmap = TerrainMap(boxes=boxes, lanes=[dummy_flat, lane])
    road_info = {
        "segments": segments,
        "stone_groups": stone_groups,
        "x_switch_slope": x_switch_slope,
        "x_switch_stairs": x_switch_stairs,
        "x_finish": x_finish_end - 0.50,
        "z_base": z_base,
    }
    return tmap, road_info


def generate_straight_road_xml(xml_out: Path, meta_out: Path) -> tuple[TerrainMap, dict[str, Any]]:
    tmap, road_info = build_straight_road_map()
    tree = ET.parse(OFFICIAL_BUMI_XML)
    root = tree.getroot()
    root.attrib["model"] = "bumi_straight_road"

    compiler = root.find("compiler")
    if compiler is not None:
        compiler.attrib["meshdir"] = MESHDIR_REL

    size_el = root.find("size")
    if size_el is None:
        size_el = ET.SubElement(root, "size")
    size_el.attrib["njmax"] = "1500"
    size_el.attrib["nconmax"] = "300"

    visual = root.find("visual")
    if visual is None:
        visual = ET.SubElement(root, "visual")
    vglobal = visual.find("global")
    if vglobal is None:
        vglobal = ET.SubElement(visual, "global")
    vglobal.attrib["offwidth"] = "1280"
    vglobal.attrib["offheight"] = "720"

    asset = root.find("asset")
    if asset is None:
        asset = ET.SubElement(root, "asset")
    # Uniform matte checker texture for the single ground plane (zero Z-fighting, zero shimmer)
    ET.SubElement(
        asset, "texture",
        name="tex_pit", type="2d", builtin="checker",
        rgb1="0.16 0.19 0.24", rgb2="0.13 0.15 0.19", width="512", height="512",
    )
    ET.SubElement(asset, "material", name="mat_pit", texture="tex_pit", texrepeat="1 1", texuniform="true", reflectance="0.0")
    ET.SubElement(asset, "material", name="mat_platform", rgba="0.70 0.74 0.79 1", roughness="0.7", reflectance="0.0")
    ET.SubElement(asset, "material", name="mat_finish", rgba="0.28 0.76 0.44 1", roughness="0.65", reflectance="0.0")
    ET.SubElement(asset, "material", name="mat_stone_a", rgba="0.93 0.56 0.20 1", roughness="0.6", reflectance="0.0")
    ET.SubElement(asset, "material", name="mat_stone_b", rgba="0.86 0.44 0.15 1", roughness="0.6", reflectance="0.0")
    ET.SubElement(asset, "material", name="mat_slope_easy", rgba="0.24 0.62 0.80 1", roughness="0.65", reflectance="0.0")
    ET.SubElement(asset, "material", name="mat_slope_med", rgba="0.16 0.48 0.72 1", roughness="0.65", reflectance="0.0")
    ET.SubElement(asset, "material", name="mat_slope_hard", rgba="0.14 0.36 0.62 1", roughness="0.65", reflectance="0.0")
    ET.SubElement(asset, "material", name="mat_stair_a", rgba="0.26 0.68 0.52 1", roughness="0.65", reflectance="0.0")
    ET.SubElement(asset, "material", name="mat_stair_b", rgba="0.18 0.54 0.42 1", roughness="0.65", reflectance="0.0")

    worldbody = root.find("worldbody")
    assert worldbody is not None

    # Update the EXISTING `ground` plane in-place instead of adding a second plane at z=0!
    # Having two planes at z=0 caused severe OpenGL Z-fighting (background flickering).
    found_ground = False
    for g in worldbody.findall("geom"):
        if g.get("name") == "ground":
            g.set("pos", "28 0 0")
            g.set("size", "90 25 0.1")
            g.set("material", "mat_pit")
            g.set("condim", "3")
            g.set("friction", "1.0 0.005 0.0001")
            g.set("group", "2")
            found_ground = True
            break
    if not found_ground:
        ET.SubElement(
            worldbody, "geom",
            name="ground", type="plane", size="90 25 0.1", pos="28 0 0",
            material="mat_pit", condim="3", friction="1.0 0.005 0.0001", group="2",
        )

    for b in tmap.boxes:
        attrib = {
            "name": b.name,
            "type": "box",
            "pos": f"{b.cx:.5f} {b.cy:.5f} {b.cz:.5f}",
            "size": f"{b.hx:.5f} {b.hy:.5f} {b.hz:.5f}",
            "material": b.material,
            "condim": "3",
            "friction": "1.0 0.005 0.0001",
            "group": "2",
        }
        if abs(b.pitch_y) > 1e-6:
            attrib["quat"] = f"{math.cos(0.5 * b.pitch_y):.6f} 0 {math.sin(0.5 * b.pitch_y):.6f} 0"
        ET.SubElement(worldbody, "geom", **attrib)

    xml_out.parent.mkdir(parents=True, exist_ok=True)
    tree.write(xml_out, encoding="utf-8", xml_declaration=True)
    tmap.save_json(meta_out)
    return tmap, road_info


def load_actor_any(ckpt_path: str, device: str = "cuda"):
    import torch
    from tensordict import TensorDict
    from rsl_rl.modules import ActorCritic

    dev = torch.device(device)
    ckpt = torch.load(ckpt_path, map_location=dev, weights_only=False)
    sd = ckpt["model_state_dict"]
    pol_dim = int(sd["actor.0.weight"].shape[1])
    crit_dim = int(sd["critic.0.weight"].shape[1])
    dummy_obs = TensorDict(
        {"policy": torch.zeros(1, pol_dim), "critic": torch.zeros(1, crit_dim)},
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
        init_noise_std=0.2,
    ).to(dev)
    policy.load_state_dict(sd)
    policy.eval()
    return policy, dev, pol_dim


def record_full_straight_road(
    stones_ckpt: str,
    slope_ckpt: str,
    stairs_ckpt: str,
    out_mp4: Path,
    device: str = "cuda",
    width: int = 960,
    height: int = 540,
    fps: int = 25,
    show_scan: bool = True,
) -> None:
    import torch
    from tensordict import TensorDict

    xml_path = ASSETS_DIR / "bumi_straight_road.xml"
    meta_path = ASSETS_DIR / "straight_road_meta.json"
    tmap, road_info = generate_straight_road_xml(xml_path, meta_path)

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
        episode_length_s=300.0,
        stage="stones_curriculum",
        max_difficulty=3,
    )

    pol_stones, dev, dim_stones = load_actor_any(stones_ckpt, device=device)
    pol_slope, _, dim_slope = load_actor_any(slope_ckpt, device=device)
    same_slope_stairs = (Path(slope_ckpt).resolve() == Path(stairs_ckpt).resolve())
    pol_stairs = pol_slope if same_slope_stairs else load_actor_any(stairs_ckpt, device=device)[0]
    print(f"Loaded stones policy ({dim_stones}d): {stones_ckpt}")
    print(f"Loaded slope  policy ({dim_slope}d): {slope_ckpt}")
    if not same_slope_stairs:
        print(f"Loaded stairs policy (400d): {stairs_ckpt}")

    # 9x5 height scanner for 400-dim slope/stairs policies (355 proprio + 45 raw hscan*4)
    scanner_45 = HeightScanner(x_range=(-0.25, 0.55), y_range=(-0.32, 0.32), nx=9, ny=5)

    obs = env.reset(fixed_cmd=np.array([0.50, 0.0, 0.0]), forced_lane="straight_road", force_default=True)
    x_switch_slope = float(road_info["x_switch_slope"])
    x_switch_stairs = float(road_info["x_switch_stairs"])
    x_finish = float(road_info["x_finish"])
    segments = road_info["segments"]

    def get_segment(x: float) -> dict[str, Any]:
        for s in segments:
            if s["x0"] <= x < s["x1"]:
                return s
        return segments[-1]

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg_cmd = [
        "ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{width}x{height}", "-pix_fmt", "rgb24", "-r", str(fps),
        "-i", "-", "-an", "-vcodec", "libx264", "-pix_fmt", "yuv420p",
        "-preset", "fast", "-crf", "20", str(out_mp4),
    ]
    proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
    renderer = mujoco.Renderer(env.model, height=height, width=width)
    step_stride = max(1, int(round(50 / fps)))
    total_frames = 0
    blend_steps = 15
    switch_slope_step: int | None = None
    switch_stairs_step: int | None = None
    status = "RUNNING"
    max_steps = 15000

    try:
        for step_i in range(max_steps):
            bx = float(env.data.qpos[0])
            seg = get_segment(bx)
            env.base_cmd_vx = float(seg["cmd_vx"])

            if switch_slope_step is None and bx >= x_switch_slope:
                switch_slope_step = step_i
                print(f"[SWITCH 1] step={step_i} x={bx:.2f}m -> cross-fading to Slope specialist")
            if (not same_slope_stairs) and switch_stairs_step is None and bx >= x_switch_stairs:
                switch_stairs_step = step_i
                print(f"[SWITCH 2] step={step_i} x={bx:.2f}m -> cross-fading to Stairs specialist")

            # Compute active actions
            if switch_slope_step is None or (step_i - switch_slope_step) < blend_steps:
                obs_stones_td = TensorDict(
                    {"policy": torch.from_numpy(obs["policy"]).unsqueeze(0).to(dev)},
                    batch_size=[1],
                )
                with torch.no_grad():
                    act_stones = pol_stones.act_inference(obs_stones_td)[0].cpu().numpy()
            else:
                act_stones = None

            if switch_slope_step is not None:
                q_wxyz = env.data.qpos[3:7]
                yaw = _quat_to_yaw(q_wxyz)
                h45_raw, _, _ = scanner_45.scan_analytical(tmap, env.data.qpos[:3], yaw)
                h45_scaled = np.clip(h45_raw * 4.0, -2.0, 2.0).astype(np.float32)
                obs_400 = np.concatenate([env.policy_hist.reshape(-1), h45_scaled], axis=0).astype(np.float32)
                obs_400_td = TensorDict(
                    {"policy": torch.from_numpy(obs_400).unsqueeze(0).to(dev)},
                    batch_size=[1],
                )
                if switch_stairs_step is None:
                    with torch.no_grad():
                        act_slope = pol_slope.act_inference(obs_400_td)[0].cpu().numpy()
                    alpha = min(1.0, float(step_i - switch_slope_step) / float(blend_steps))
                    if alpha < 1.0 and act_stones is not None:
                        act = (1.0 - alpha) * act_stones + alpha * act_slope
                        active_pol = f"Blend->Slope({alpha:.0%})"
                    else:
                        act = act_slope
                        active_pol = "Slope+Stairs" if same_slope_stairs else "Slope(6/11/15)"
                else:
                    with torch.no_grad():
                        act_stairs = pol_stairs.act_inference(obs_400_td)[0].cpu().numpy()
                    alpha2 = min(1.0, float(step_i - switch_stairs_step) / float(blend_steps))
                    if alpha2 < 1.0:
                        with torch.no_grad():
                            act_slope = pol_slope.act_inference(obs_400_td)[0].cpu().numpy()
                        act = (1.0 - alpha2) * act_slope + alpha2 * act_stairs
                        active_pol = f"Blend->Stairs({alpha2:.0%})"
                    else:
                        act = act_stairs
                        active_pol = "Stairs(8/12cm)"
            else:
                assert act_stones is not None
                act = act_stones
                active_pol = "Flat+Stones(v17)"

            obs, _, term, trunc, info = env.step(act)
            q_wxyz = env.data.qpos[3:7]
            roll, pitch = _quat_to_euler_rp(q_wxyz[0], q_wxyz[1], q_wxyz[2], q_wxyz[3])
            bx_new = float(env.data.qpos[0])
            by_new = float(env.data.qpos[1])
            bz_new = float(env.data.qpos[2])
            gz_now = float(tmap.query_height(np.array([bx_new]), np.array([by_new]))[0])
            fell_real = bool(
                math.hypot(roll, pitch) > 0.85
                or (bz_new - gz_now) < 0.20
                or abs(by_new) > 1.05
                or (bx_new < x_switch_slope and bz_new < road_info["z_base"] + 0.16)
            )
            reached = bx_new >= x_finish

            if step_i % step_stride == 0 or fell_real or reached:
                cam = mujoco.MjvCamera()
                cam.type = mujoco.mjtCamera.mjCAMERA_FREE
                cam.lookat[:] = [bx_new + 0.45, 0.0, max(0.55, bz_new + 0.05)]
                cam.distance = 2.85
                cam.azimuth = -122
                cam.elevation = -18
                renderer.update_scene(env.data, camera=cam)

                if show_scan:
                    yaw = _quat_to_yaw(q_wxyz)
                    sc_use = scanner_45 if switch_slope_step is not None else env.scanner
                    _, wz, wxy = sc_use.scan_analytical(tmap, env.data.qpos[:3], yaw)
                    scn = renderer.scene
                    for k in range(len(wz)):
                        if scn.ngeom >= scn.maxgeom:
                            break
                        g = scn.geoms[scn.ngeom]
                        rgba = (
                            np.array([0.1, 0.95, 1.0, 0.85], dtype=np.float32)
                            if wz[k] > 0.05
                            else np.array([1.0, 0.25, 0.25, 0.85], dtype=np.float32)
                        )
                        mujoco.mjv_initGeom(
                            g,
                            mujoco.mjtGeom.mjGEOM_SPHERE,
                            np.array([0.012, 0.0, 0.0], dtype=np.float64),
                            np.array([wxy[k, 0], wxy[k, 1], wz[k] + 0.014], dtype=np.float64),
                            np.eye(3, dtype=np.float64).reshape(-1),
                            rgba,
                        )
                        scn.ngeom += 1

                im = Image.fromarray(renderer.render())
                draw = ImageDraw.Draw(im)
                draw.rectangle([12, 12, 600, 92], fill=(15, 20, 28))
                cur_seg = get_segment(bx_new)
                draw.text(
                    (22, 18),
                    f"Straight Road Parkour | {cur_seg['name']} | x = {bx_new:5.2f} / {x_finish:5.2f} m",
                    fill=(255, 240, 140),
                )
                draw.text(
                    (22, 42),
                    f"t={step_i*0.02:5.1f}s | vx={info['vx']:4.2f} (cmd {float(env.cmd[0]):.2f}) m/s | Pitch={math.degrees(pitch):+4.1f} deg | Roll={math.degrees(roll):+4.1f} deg",
                    fill=(140, 235, 255),
                )
                st_txt = "FINISHED!" if reached else ("FELL" if fell_real else "RUNNING")
                draw.text((22, 66), f"Controller: {active_pol} | Status: {st_txt}", fill=(200, 230, 210))
                assert proc.stdin is not None
                proc.stdin.write(np.asarray(im, dtype=np.uint8).tobytes())
                total_frames += 1

            if fell_real:
                status = f"FELL at x={bx_new:.2f}m ({get_segment(bx_new)['name']})"
                for _ in range(fps):
                    proc.stdin.write(np.asarray(im, dtype=np.uint8).tobytes())
                    total_frames += 1
                break
            if reached:
                status = f"DONE! x={bx_new:.2f}m"
                for _ in range(fps):
                    proc.stdin.write(np.asarray(im, dtype=np.uint8).tobytes())
                    total_frames += 1
                break
        print(f"[STRAIGHT ROAD] steps={step_i+1}, final_x={bx_new:.2f}/{x_finish:.2f}m, status={status}")
    finally:
        renderer.close()
        if proc.stdin is not None:
            proc.stdin.close()
        proc.wait()

    print(f"[VIDEO] Saved {out_mp4} ({total_frames} frames, {total_frames/fps:.1f}s @ {fps}fps)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stones-ckpt", type=str, required=True)
    parser.add_argument("--slope-ckpt", type=str, default=None)
    parser.add_argument("--stairs-ckpt", type=str, required=True)
    parser.add_argument("--out", type=str, default=str(PKG_DIR / "outputs/bumi_full_straight_road.mp4"))
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--no-scan", action="store_true")
    args = parser.parse_args()
    record_full_straight_road(
        stones_ckpt=args.stones_ckpt,
        slope_ckpt=args.slope_ckpt or args.stairs_ckpt,
        stairs_ckpt=args.stairs_ckpt,
        out_mp4=Path(args.out),
        device=args.device,
        show_scan=(not args.no_scan),
    )
