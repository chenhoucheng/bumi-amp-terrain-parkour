"""Build, verify, and visualize the Noetix Bumi 21-DoF Parkour Terrain Arena.

Checks performed:
1. Generates `assets/bumi_parkour_arena.xml` + `assets/arena_meta.json` from official `bumi.xml`.
2. Verifies all square stepping-stone edge gaps strictly exceed Bumi's 19.5 cm foot length.
3. Cross-validates analytical `HeightScanner` against MuJoCo `mj_ray` across all terrain types (< 1 mm).
4. Renders multi-view offscreen verification sheets into `outputs/`:
   - `outputs/arena_overview.png` (overview + slope + stairs + combo)
   - `outputs/stones_and_heightscan.png` (square stepping stones close-up + 9x5 height-scan heatmap)
5. Optionally launches interactive MuJoCo viewer with `--interactive`.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bumi_sim.terrain_parkour.height_scanner import HeightScanner
from bumi_sim.terrain_parkour.terrain_builder import (
    BUMI_FOOT_LENGTH,
    BUMI_STAND_BASE_Z,
    PKG_DIR,
    TerrainMap,
    generate_arena_xml,
)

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


def set_robot_pose(model: mujoco.MjModel, data: mujoco.MjData, x: float, y: float, ground_z: float) -> None:
    mujoco.mj_resetData(model, data)
    data.qpos[0] = x
    data.qpos[1] = y
    data.qpos[2] = ground_z + BUMI_STAND_BASE_Z
    data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    for i in range(1, model.njnt):
        jname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i)
        data.qpos[6 + i] = OFFICIAL_DEFAULT_POS.get(jname, 0.0)
    mujoco.mj_forward(model, data)


def render_free_cam(
    renderer: mujoco.Renderer,
    data: mujoco.MjData,
    lookat: tuple[float, float, float],
    distance: float,
    azimuth: float,
    elevation: float,
    scan_pts_xyz: np.ndarray | None = None,
) -> Image.Image:
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = lookat
    cam.distance = distance
    cam.azimuth = azimuth
    cam.elevation = elevation
    renderer.update_scene(data, camera=cam)

    # Overlay 9x5 height-scan sample points as bright cyan/red spheres if provided
    if scan_pts_xyz is not None:
        scn = renderer.scene
        for pt in scan_pts_xyz:
            if scn.ngeom >= scn.maxgeom:
                break
            g = scn.geoms[scn.ngeom]
            rgba = np.array([0.1, 0.95, 1.0, 0.9], dtype=np.float32) if pt[2] > 0.05 else np.array([1.0, 0.2, 0.2, 0.9], dtype=np.float32)
            mujoco.mjv_initGeom(
                g,
                mujoco.mjtGeom.mjGEOM_SPHERE,
                np.array([0.016, 0.0, 0.0], dtype=np.float64),
                np.array([pt[0], pt[1], pt[2] + 0.015], dtype=np.float64),
                np.eye(3, dtype=np.float64).reshape(-1),
                rgba,
            )
            scn.ngeom += 1

    return Image.fromarray(renderer.render())


def draw_heightmap_panel(wz: np.ndarray, nx: int, ny: int, width: int, height: int, title: str) -> Image.Image:
    """Render a clean PIL heatmap of the 9x5 height scan (top = forward +X, left = +Y)."""
    img = Image.new("RGB", (width, height), (22, 26, 34))
    draw = ImageDraw.Draw(img)
    draw.text((16, 12), title, fill=(235, 240, 248))

    grid = wz.reshape(nx, ny)
    z_min = float(grid.min())
    z_max = float(max(grid.max(), z_min + 0.05))

    pad_l, pad_t, pad_r, pad_b = 56, 48, 28, 36
    cell_w = (width - pad_l - pad_r) // ny
    cell_h = (height - pad_t - pad_b) // nx

    for ix in range(nx):
        # Display forward (+X) at top
        row = nx - 1 - ix
        for iy in range(ny):
            # Display left (+Y) on left
            col = ny - 1 - iy
            val = float(grid[ix, iy])
            t = np.clip((val - z_min) / (z_max - z_min), 0.0, 1.0)
            if val < 0.05 and z_max > 0.25:
                # Deep pit between stepping stones -> dark crimson
                color = (140, 32, 40)
            else:
                r = int(40 + 205 * t)
                g = int(80 + 135 * (1.0 - abs(t - 0.5) * 1.6))
                b = int(190 * (1.0 - t) + 35)
                color = (r, max(40, min(255, g)), b)
            x0 = pad_l + col * cell_w
            y0 = pad_t + row * cell_h
            draw.rectangle([x0 + 2, y0 + 2, x0 + cell_w - 2, y0 + cell_h - 2], fill=color, outline=(50, 58, 70))
            draw.text((x0 + 8, y0 + cell_h // 2 - 6), f"{val:.2f}", fill=(255, 255, 255))

    draw.text((12, height - 24), "Top = Forward (+X: -0.20..+0.92m) | Left = +Y (-0.28..+0.28m) | Values: terrain z (m)", fill=(180, 190, 205))
    return img


def make_grid(images: list[tuple[str, Image.Image]], cols: int = 2) -> Image.Image:
    w, h = images[0][1].size
    rows = (len(images) + cols - 1) // cols
    canvas = Image.new("RGB", (w * cols, h * rows), (18, 22, 28))
    draw = ImageDraw.Draw(canvas)
    for idx, (label, im) in enumerate(images):
        r, c = divmod(idx, cols)
        canvas.paste(im, (c * w, r * h))
        draw.rectangle([c * w + 8, r * h + 8, c * w + 8 + len(label) * 7 + 16, r * h + 30], fill=(15, 20, 28))
        draw.text((c * w + 16, r * h + 13), label, fill=(245, 248, 255))
    return canvas


def run_verification(interactive: bool = False) -> None:
    xml_path, meta_path, tmap = generate_arena_xml()
    print(f"[1/4] Generated arena XML: {xml_path}")
    print(f"      Metadata JSON:       {meta_path} ({len(tmap.boxes)} boxes, {len(tmap.lanes)} lanes)")

    # Verify square stone gaps > Bumi foot length
    print(f"[2/4] Checking square stepping stone gaps vs Bumi foot length ({BUMI_FOOT_LENGTH*100:.2f} cm):")
    for ln in tmap.lanes:
        if ln.terrain_type == "stones":
            xs = [s[0] for s in ln.stone_centers]
            sz = ln.stone_centers[0][3]
            gaps = [xs[i + 1] - xs[i] - sz for i in range(len(xs) - 1)]
            min_gap = min(gaps)
            assert min_gap > BUMI_FOOT_LENGTH, f"Gap too small in {ln.name}: {min_gap:.4f}"
            print(f"      {ln.name:12s}: stone={sz*100:.0f}x{sz*100:.0f} cm, min_gap_x={min_gap*100:.1f} cm [OK > 19.5 cm]")

    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)
    scanner = HeightScanner()

    # Cross-validate analytical height scan vs mj_ray on representative poses
    test_poses = [
        ("slope_med_up", 2.0, 5.2, 0.0),
        ("stairs_med_up", 2.0, 13.0, 0.0),
        ("stones_med_start", 0.85, 20.8, 0.0),
        ("stones_hard_mid", 2.30, 23.4, 0.15),
        ("combo_mid", 5.2, -3.0, -0.10),
    ]
    print("[3/4] Cross-validating analytical HeightScanner vs MuJoCo mj_ray:")
    max_global_err = 0.0
    for tag, px, py, pyaw in test_poses:
        gz = float(tmap.query_height(np.array([px]), np.array([py]))[0])
        set_robot_pose(model, data, px, py, gz)
        _, wz_ana, _ = scanner.scan_analytical(tmap, data.qpos[:3], pyaw)
        _, wz_ray, _ = scanner.scan_raycast(model, data, data.qpos[:3], pyaw)
        err = float(np.max(np.abs(wz_ana - wz_ray)))
        max_global_err = max(max_global_err, err)
        print(f"      {tag:18s}: max |ana - mj_ray| = {err*1000:.3f} mm")
    assert max_global_err < 1e-3, f"HeightScanner mismatch! max_err={max_global_err:.6f} m"
    print(f"      PASSED (< 1.0 mm, worst = {max_global_err*1000:.3f} mm)")

    # Render verification sheets
    out_dir = PKG_DIR / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    renderer = mujoco.Renderer(model, height=420, width=640)

    # Sheet 1: Arena overview, Slopes, Stairs, Combo
    set_robot_pose(model, data, 0.2, 0.0, 0.0)
    im_over = render_free_cam(renderer, data, (4.5, 11.5, 0.3), distance=22.0, azimuth=-145, elevation=-35)

    set_robot_pose(model, data, 2.0, 5.2, float(tmap.query_height(np.array([2.0]), np.array([5.2]))[0]))
    _, wz_sl, wxy_sl = scanner.scan_analytical(tmap, data.qpos[:3], 0.0)
    pts_sl = np.column_stack([wxy_sl, wz_sl])
    im_slope = render_free_cam(renderer, data, (2.6, 5.2, 0.35), distance=3.2, azimuth=-130, elevation=-22, scan_pts_xyz=pts_sl)

    set_robot_pose(model, data, 1.9, 13.0, float(tmap.query_height(np.array([1.9]), np.array([13.0]))[0]))
    _, wz_st, wxy_st = scanner.scan_analytical(tmap, data.qpos[:3], 0.0)
    pts_st = np.column_stack([wxy_st, wz_st])
    im_stairs = render_free_cam(renderer, data, (2.4, 13.0, 0.35), distance=3.2, azimuth=-130, elevation=-24, scan_pts_xyz=pts_st)

    set_robot_pose(model, data, 7.6, -3.0, 0.40)
    im_combo = render_free_cam(renderer, data, (7.0, -3.0, 0.45), distance=5.5, azimuth=-135, elevation=-28)

    sheet1 = make_grid(
        [
            ("1. Full 11-Lane Parkour Arena Overview", im_over),
            ("2. Slope Medium (11 deg) + 9x5 Height Scan", im_slope),
            ("3. Stairs Medium (8 cm) + 9x5 Height Scan", im_stairs),
            ("4. Combo Course (Slope -> Stairs -> Square Stones)", im_combo),
        ],
        cols=2,
    )
    p1 = out_dir / "arena_overview.png"
    sheet1.save(p1)

    # Sheet 2: Square Stepping Stones close-up (Easy / Med / Hard) + 9x5 Heightmap heatmap
    set_robot_pose(model, data, 0.85, 20.8, 0.40)
    _, wz_sm, wxy_sm = scanner.scan_analytical(tmap, data.qpos[:3], 0.0)
    pts_sm = np.column_stack([wxy_sm, wz_sm])
    im_s_side = render_free_cam(renderer, data, (1.55, 20.8, 0.42), distance=2.3, azimuth=-125, elevation=-22, scan_pts_xyz=pts_sm)
    im_s_top = render_free_cam(renderer, data, (1.55, 20.8, 0.40), distance=2.1, azimuth=-90, elevation=-85, scan_pts_xyz=pts_sm)

    set_robot_pose(model, data, 0.85, 23.4, 0.40)
    _, wz_sh, wxy_sh = scanner.scan_analytical(tmap, data.qpos[:3], 0.0)
    pts_sh = np.column_stack([wxy_sh, wz_sh])
    im_s_hard = render_free_cam(renderer, data, (1.55, 23.4, 0.42), distance=2.3, azimuth=-125, elevation=-22, scan_pts_xyz=pts_sh)
    im_hmap = draw_heightmap_panel(wz_sm, scanner.nx, scanner.ny, 640, 420, "9x5 Height Scan on Square Stones Med (Red = 40cm Pit)")

    sheet2 = make_grid(
        [
            ("1. Square Stones Med (20x20cm, gap 24cm > 19.5cm foot)", im_s_side),
            ("2. Top-Down View: Foot Length vs Stone Gap", im_s_top),
            ("3. Square Stones Hard (18x18cm, gap 27cm, dz=+-6cm)", im_s_hard),
            ("4. 9x5 Local Height Scan Values (Cyan=Stone, Red=Pit)", im_hmap),
        ],
        cols=2,
    )
    p2 = out_dir / "stones_and_heightscan.png"
    sheet2.save(p2)
    renderer.close()
    print(f"[4/4] Saved verification sheets:\n      - {p1}\n      - {p2}")

    if interactive:
        from mujoco import viewer as mj_viewer
        set_robot_pose(model, data, 0.85, 20.8, 0.40)
        print("Launching interactive MuJoCo viewer (close window to exit)...")
        mj_viewer.launch(model, data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--interactive", action="store_true", help="Open interactive MuJoCo viewer after checks")
    args = parser.parse_args()
    run_verification(interactive=args.interactive)
