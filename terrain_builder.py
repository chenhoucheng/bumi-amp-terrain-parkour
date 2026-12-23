"""Stepping-Stones-First Procedural Terrain Builder for Noetix Bumi 21-DoF RL (v10).

Drops all slopes and stairs to dedicate 100% of arena & training capacity to:
  - Flat walking (`flat_base`)
  - BeamDojo-style Stage-1 Virtual-Pit stepping stones (`stones_l0_virtual`):
      physically solid flat floor at z=0.35 m (zero fatal pit falls during Stage A),
      visual-only orange stone caps in MuJoCo, and TRUE 35 cm deep-pit stone geometry
      in `TerrainMap` so HeightScanner & 15-point foot-overhang see real pits!
  - 5-level progressive Real-Pit stepping stones (`stones_l1` .. `stones_l5`), placed
    FIRST right at x = 1.5 m (1.5 m flat approach -> 12 alternating stones -> 2.5 m finish):
      * L1: 15 cm pit, 28x20 cm, step_dx=26 cm (same-col gap=24 cm), dz=0
      * L2: 35 cm pit, 26x18 cm, step_dx=27 cm (same-col gap=28 cm), dz=0
      * L3: 35 cm pit, 24x18 cm, step_dx=29 cm (same-col gap=34 cm), dz=0
      * L4: 35 cm pit, 22x16 cm, step_dx=30 cm (same-col gap=38 cm), dz=+-2 cm
      * L5: 35 cm pit, 20x16 cm, step_dx=32 cm (same-col gap=44 cm), dz=+-3 cm

Lateral stone width stays >= 16 cm (Bumi foot width = 8.26 cm -> >= +-3.8 cm lateral margin)
to respect Bumi's tight ankle_roll limit (+-0.17 rad), while longitudinal same-column gap
scales smoothly from 24 cm to 44 cm (> 19.46 cm foot length).
"""
from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PKG_DIR = Path(__file__).resolve().parent
ASSETS_DIR = PKG_DIR / "assets"
OFFICIAL_BUMI_XML = (
    ROOT / "repos/noetix_bumi_lab/source/NoetixBumi/NoetixBumi/assets/robots/bumi/bumi.xml"
)
MESHDIR_REL = (
    "../../../repos/noetix_bumi_lab/source/NoetixBumi/NoetixBumi/assets/robots/bumi/meshes/"
)

# Measured from official l_ankle_roll_link.STL in standing pose
BUMI_FOOT_LENGTH = 0.1946  # 19.46 cm
BUMI_FOOT_WIDTH = 0.0826   # 8.26 cm
BUMI_STAND_BASE_Z = 0.473  # nominal standing base_link z above support surface


@dataclass
class BoxPrimitive:
    """Axis-aligned or Y-pitched box geom.

    `collidable=True` emits a physical MuJoCo geom in group=2.
    `collidable=False` emits a visual-only geom (contype=0, conaffinity=0, group=1)
    while still participating in `TerrainMap` analytical height/foothold queries when
    `in_tmap=True`. Conversely, `in_tmap=False` emits a physical safety floor in MuJoCo
    that is invisible to `TerrainMap` height scans (BeamDojo Stage-1 virtual-pit trick).
    """
    name: str
    cx: float
    cy: float
    cz: float
    hx: float
    hy: float
    hz: float
    pitch_y: float = 0.0
    material: str = "mat_platform"
    kind: str = "platform"  # platform | stone | safety_floor
    lane_name: str = ""
    top_z: float = 0.0
    collidable: bool = True
    in_tmap: bool = True


@dataclass
class LaneSpec:
    """Metadata for one parallel terrain lane."""
    name: str
    terrain_type: str  # flat | stones
    difficulty: int    # 0=virtual, 1..5=real pit levels
    y_center: float
    y_half_width: float
    spawn_xyz: list[float]  # support surface (x, y, z_ground) at start
    x_start: float
    x_end: float
    use_raw_base_height: bool = False
    is_virtual_pit: bool = False
    stone_centers: list[list[float]] = field(default_factory=list)  # [[x, y, top_z, size_x, size_y], ...]
    notes: str = ""


class TerrainMap:
    """Exact vectorized analytical height & foothold map matching MuJoCo box geoms."""

    def __init__(self, boxes: list[BoxPrimitive], lanes: list[LaneSpec]):
        self.boxes = boxes
        self.lanes = lanes
        self.lane_by_name = {ln.name: ln for ln in lanes}
        self._build_arrays()

    def _build_arrays(self) -> None:
        tmap_boxes = [b for b in self.boxes if b.in_tmap]
        n = len(tmap_boxes)
        self.cx = np.array([b.cx for b in tmap_boxes], dtype=np.float64)
        self.cy = np.array([b.cy for b in tmap_boxes], dtype=np.float64)
        self.cz = np.array([b.cz for b in tmap_boxes], dtype=np.float64)
        self.hx = np.array([b.hx for b in tmap_boxes], dtype=np.float64)
        self.hy = np.array([b.hy for b in tmap_boxes], dtype=np.float64)
        self.hz = np.array([b.hz for b in tmap_boxes], dtype=np.float64)
        self.pitch = np.array([b.pitch_y for b in tmap_boxes], dtype=np.float64)
        self.cos_p = np.cos(self.pitch)
        self.sin_p = np.sin(self.pitch)
        self.tan_p = np.tan(self.pitch)
        self.x_min = self.cx - (self.hx * np.abs(self.cos_p) + self.hz * np.abs(self.sin_p)) - 1e-5
        self.x_max = self.cx + (self.hx * np.abs(self.cos_p) + self.hz * np.abs(self.sin_p)) + 1e-5
        self.y_min = self.cy - self.hy - 1e-5
        self.y_max = self.cy + self.hy + 1e-5
        self.n_boxes = n

    def query_height(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Return exact top surface height z at world points (x, y). Shape matches input."""
        x_arr = np.asarray(x, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64)
        orig_shape = x_arr.shape
        xf = x_arr.reshape(-1)
        yf = y_arr.reshape(-1)

        out = np.zeros_like(xf)
        if self.n_boxes == 0:
            return out.reshape(orig_shape)

        qx0, qx1 = float(xf.min()), float(xf.max())
        qy0, qy1 = float(yf.min()), float(yf.max())
        cand = np.nonzero(
            (self.x_max >= qx0) & (self.x_min <= qx1) & (self.y_max >= qy0) & (self.y_min <= qy1)
        )[0]
        if cand.size == 0:
            return out.reshape(orig_shape)

        dx = xf[:, None] - self.cx[None, cand]
        dy = np.abs(yf[:, None] - self.cy[None, cand])
        in_y = dy <= self.hy[None, cand] + 1e-7

        cos_p = self.cos_p[None, cand]
        sin_p = self.sin_p[None, cand]
        tan_p = self.tan_p[None, cand]
        hx = self.hx[None, cand]
        hz = self.hz[None, cand]
        cz = self.cz[None, cand]

        u = (dx - hz * sin_p) / cos_p
        in_u = np.abs(u) <= hx + 1e-7
        z_top = cz + hz / cos_p - dx * tan_p

        valid = in_y & in_u
        z_masked = np.where(valid, z_top, -1e9)
        max_z = np.max(z_masked, axis=1)
        out = np.maximum(0.0, max_z)
        return out.reshape(orig_shape)

    def get_lane_at_y(self, y: float) -> LaneSpec | None:
        best = None
        best_dist = 1e9
        for ln in self.lanes:
            d = abs(y - ln.y_center)
            if d <= ln.y_half_width + 0.5 and d < best_dist:
                best = ln
                best_dist = d
        return best

    def to_dict(self) -> dict[str, Any]:
        return {
            "bumi_foot_length": BUMI_FOOT_LENGTH,
            "bumi_foot_width": BUMI_FOOT_WIDTH,
            "bumi_stand_base_z": BUMI_STAND_BASE_Z,
            "lanes": [asdict(ln) for ln in self.lanes],
            "boxes": [asdict(b) for b in self.boxes],
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "TerrainMap":
        boxes = [BoxPrimitive(**b) for b in d["boxes"]]
        lanes = [LaneSpec(**ln) for ln in d["lanes"]]
        return cls(boxes=boxes, lanes=lanes)

    def save_json(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load_json(cls, path: Path) -> "TerrainMap":
        with open(path, "r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f))


def _make_flat_box(
    name: str,
    x0: float,
    x1: float,
    y_center: float,
    half_w: float,
    z_bottom: float,
    z_top: float,
    material: str,
    kind: str,
    lane_name: str,
    collidable: bool = True,
    in_tmap: bool = True,
) -> BoxPrimitive:
    cx = 0.5 * (x0 + x1)
    hx = 0.5 * (x1 - x0)
    cz = 0.5 * (z_bottom + z_top)
    hz = 0.5 * (z_top - z_bottom)
    return BoxPrimitive(
        name=name,
        cx=cx,
        cy=y_center,
        cz=cz,
        hx=hx,
        hy=half_w,
        hz=hz,
        pitch_y=0.0,
        material=material,
        kind=kind,
        lane_name=lane_name,
        top_z=z_top,
        collidable=collidable,
        in_tmap=in_tmap,
    )


def _add_real_stones_lane(
    boxes: list[BoxPrimitive],
    lanes: list[LaneSpec],
    name: str,
    difficulty: int,
    y_center: float,
    pit_depth: float,
    stone_len_x: float,
    stone_wid_y: float,
    first_gap_x: float,
    step_dx: float,
    y_stagger: float,
    dz_pattern: list[float],
    n_stones: int = 12,
) -> None:
    """Build a real-pit stepping-stone lane starting right at x = 0.0 (1.5 m start deck -> stones -> 2.5 m finish)."""
    half_w = 0.70
    x_deck_end = 1.50
    boxes.append(
        _make_flat_box(
            f"{name}_start_deck",
            -0.30,
            x_deck_end,
            y_center,
            half_w,
            0.0,
            pit_depth,
            "mat_platform",
            "platform",
            name,
        )
    )

    half_x = 0.5 * stone_len_x
    half_y = 0.5 * stone_wid_y
    cx_cur = x_deck_end + first_gap_x + half_x
    stone_centers: list[list[float]] = []

    for i in range(n_stones):
        cx = cx_cur
        sign = 1.0 if (i % 2 == 0) else -1.0
        cy = y_center + sign * y_stagger
        dz = dz_pattern[i % len(dz_pattern)]
        top_z = pit_depth + dz
        mat = "mat_stone_a" if i % 2 == 0 else "mat_stone_b"
        boxes.append(
            _make_flat_box(
                f"{name}_s{i+1:02d}",
                cx - half_x,
                cx + half_x,
                cy,
                half_y,
                0.0,
                top_z,
                mat,
                "stone",
                name,
            )
        )
        stone_centers.append([round(cx, 4), round(cy, 4), round(top_z, 4), stone_len_x, stone_wid_y])
        cx_cur += step_dx

    x_end_plat_0 = stone_centers[-1][0] + half_x + first_gap_x
    x_end_plat_1 = x_end_plat_0 + 2.50
    boxes.append(
        _make_flat_box(
            f"{name}_end_deck",
            x_end_plat_0,
            x_end_plat_1,
            y_center,
            half_w,
            0.0,
            pit_depth,
            "mat_platform",
            "platform",
            name,
        )
    )

    same_col_gap = 2.0 * step_dx - stone_len_x
    lanes.append(
        LaneSpec(
            name=name,
            terrain_type="stones",
            difficulty=difficulty,
            y_center=y_center,
            y_half_width=half_w,
            spawn_xyz=[0.25, y_center, pit_depth],
            x_start=0.25,
            x_end=round(x_end_plat_1, 3),
            use_raw_base_height=True,
            is_virtual_pit=False,
            stone_centers=stone_centers,
            notes=(
                f"pit={pit_depth*100:.0f}cm, rect {stone_len_x*100:.0f}x{stone_wid_y*100:.0f}cm, "
                f"step_dx={step_dx*100:.0f}cm, same_col_gap={same_col_gap*100:.0f}cm, "
                f"dz={dz_pattern if any(dz_pattern) else [0]}"
            ),
        )
    )


def _add_virtual_pit_stones_lane(
    boxes: list[BoxPrimitive],
    lanes: list[LaneSpec],
    name: str,
    y_center: float,
    pit_depth: float = 0.35,
) -> None:
    """BeamDojo Stage-1 Virtual-Pit Lane:

    - MuJoCo physics: ONE continuous flat collision slab at z = pit_depth spanning the entire lane
      (`in_tmap=False`), so the robot NEVER dies from stepping into a gap during Stage A.
    - MuJoCo visuals + TerrainMap: progressive 14-stone sequence covering L1..L5 sizes & spacings
      (`collidable=False`, `in_tmap=True`), so HeightScanner & 15-point foot-overhang perceive the
      EXACT 35 cm deep pits!
    """
    half_w = 0.70
    x_deck_end = 1.50
    y_stagger = 0.100

    # Progressive 12-stone curriculum inside the virtual lane matching L1..L3:
    # 4 L1 (28x20, dx=26) -> 4 L2 (26x18, dx=27) -> 4 L3 (24x18, dx=29)
    stone_schedule = (
        [(0.28, 0.20, 0.26)] * 4
        + [(0.26, 0.18, 0.27)] * 4
        + [(0.24, 0.18, 0.29)] * 4
    )

    # Start & end decks in TerrainMap (visual-only since physical safety floor already covers them)
    boxes.append(
        _make_flat_box(
            f"{name}_start_tmap",
            -0.30,
            x_deck_end,
            y_center,
            half_w,
            0.0,
            pit_depth,
            "mat_platform",
            "platform",
            name,
            collidable=False,
            in_tmap=True,
        )
    )

    cx_cur = x_deck_end + 0.05 + 0.5 * stone_schedule[0][0]
    stone_centers: list[list[float]] = []
    for i, (s_len, s_wid, step_dx) in enumerate(stone_schedule):
        hx, hy = 0.5 * s_len, 0.5 * s_wid
        cx = cx_cur
        sign = 1.0 if (i % 2 == 0) else -1.0
        cy = y_center + sign * y_stagger
        mat = "mat_stone_a" if i % 2 == 0 else "mat_stone_b"
        # Visual marker raised by +1 mm above safety floor so it renders crisply without Z-fighting
        boxes.append(
            _make_flat_box(
                f"{name}_s{i+1:02d}",
                cx - hx,
                cx + hx,
                cy,
                hy,
                0.0,
                pit_depth,
                mat,
                "stone",
                name,
                collidable=False,
                in_tmap=True,
            )
        )
        stone_centers.append([round(cx, 4), round(cy, 4), round(pit_depth, 4), s_len, s_wid])
        cx_cur += step_dx

    last_hx = 0.5 * stone_schedule[-1][0]
    x_end_plat_0 = stone_centers[-1][0] + last_hx + 0.05
    x_end_plat_1 = x_end_plat_0 + 2.50
    boxes.append(
        _make_flat_box(
            f"{name}_end_tmap",
            x_end_plat_0,
            x_end_plat_1,
            y_center,
            half_w,
            0.0,
            pit_depth,
            "mat_platform",
            "platform",
            name,
            collidable=False,
            in_tmap=True,
        )
    )

    # Physical safety floor covering the entire lane at z = pit_depth (invisible to TerrainMap!)
    boxes.append(
        _make_flat_box(
            f"{name}_safety_floor",
            -0.30,
            x_end_plat_1,
            y_center,
            half_w,
            0.0,
            pit_depth,
            "mat_virtual_floor",
            "safety_floor",
            name,
            collidable=True,
            in_tmap=False,
        )
    )

    lanes.append(
        LaneSpec(
            name=name,
            terrain_type="stones",
            difficulty=0,
            y_center=y_center,
            y_half_width=half_w,
            spawn_xyz=[0.25, y_center, pit_depth],
            x_start=0.25,
            x_end=round(x_end_plat_1, 3),
            use_raw_base_height=True,
            is_virtual_pit=True,
            stone_centers=stone_centers,
            notes="BeamDojo Stage-1 Virtual-Pit (solid z=35cm physics floor, real 35cm pit heightmap, 14 progressive stones)",
        )
    )


def build_arena_map() -> TerrainMap:
    """Build the dedicated Flat + Stepping-Stones-First arena (NO slopes, NO stairs).

    Parallel lanes along Y (spaced 3.0 m apart), ALL starting at x = 0.0:
      - y = -6.0 m : stones_l0_virtual (BeamDojo Stage-1 virtual-pit 12-stone lane matching L1..L3)
      - y = -3.0 m : flat_base         (flat walking runway [0, 12 m])
      - y =  0.0 m : stones_l1         (15 cm pit, 28x20 cm, step_dx=26 cm, dz=0)
      - y =  3.0 m : stones_l2         (35 cm pit, 26x18 cm, step_dx=27 cm, dz=0)
      - y =  6.0 m : stones_l3         (35 cm pit, 24x18 cm, step_dx=29 cm, dz=0)
    """
    boxes: list[BoxPrimitive] = []
    lanes: list[LaneSpec] = []

    # 1. BeamDojo Stage-1 virtual-pit lane (y = -6.0 m)
    _add_virtual_pit_stones_lane(boxes, lanes, name="stones_l0_virtual", y_center=-6.0, pit_depth=0.35)

    # 2. Pure flat walking lane (y = -3.0 m)
    lanes.append(
        LaneSpec(
            name="flat_base",
            terrain_type="flat",
            difficulty=0,
            y_center=-3.0,
            y_half_width=0.70,
            spawn_xyz=[0.5, -3.0, 0.0],
            x_start=0.0,
            x_end=12.0,
            use_raw_base_height=False,
            is_virtual_pit=False,
            notes="Flat straight walking runway [0.0, 12.0 m] at z=0",
        )
    )

    # 3. 3-level Real-Pit Stepping Stones (L1..L3, physically matched to Bumi's 51.3 cm leg & 19.46 cm foot)
    real_stone_specs = [
        # (name, diff, y_c, pit, s_len, s_wid, gap0, dx, y_stag, dz_pat, n)
        ("stones_l1", 1, 0.0, 0.15, 0.28, 0.20, 0.05, 0.26, 0.100, [0.0], 12),
        ("stones_l2", 2, 3.0, 0.35, 0.26, 0.18, 0.05, 0.27, 0.100, [0.0], 12),
        ("stones_l3", 3, 6.0, 0.35, 0.24, 0.18, 0.06, 0.29, 0.100, [0.0], 12),
    ]
    for sn, diff, yc, pit, sl, sw, g0, dx, ys, dzp, ns in real_stone_specs:
        _add_real_stones_lane(boxes, lanes, sn, diff, yc, pit, sl, sw, g0, dx, ys, dzp, n_stones=ns)

    return TerrainMap(boxes=boxes, lanes=lanes)


def generate_arena_xml(
    xml_out: Path | None = None,
    meta_out: Path | None = None,
) -> tuple[Path, Path, TerrainMap]:
    """Generate `bumi_parkour_arena.xml` and `arena_meta.json` from official `bumi.xml`."""
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    xml_out = xml_out or (ASSETS_DIR / "bumi_parkour_arena.xml")
    meta_out = meta_out or (ASSETS_DIR / "arena_meta.json")

    tmap = build_arena_map()

    tree = ET.parse(OFFICIAL_BUMI_XML)
    root = tree.getroot()
    root.set("model", "BUMI_V3.0_Stepping_Stones_Arena_v10")

    compiler = root.find("compiler")
    if compiler is not None:
        compiler.set("meshdir", MESHDIR_REL)

    size_el = root.find("size")
    if size_el is None:
        size_el = ET.SubElement(root, "size")
    size_el.set("njmax", "1500")
    size_el.set("nconmax", "300")

    visual = root.find("visual")
    if visual is None:
        visual = ET.Element("visual")
        root.insert(2, visual)
    glob = visual.find("global")
    if glob is None:
        glob = ET.SubElement(visual, "global")
    glob.set("offwidth", "1280")
    glob.set("offheight", "720")

    asset = root.find("asset")
    assert asset is not None
    materials = {
        "mat_platform": ("0.42 0.47 0.54 1", "0.7"),
        "mat_virtual_floor": ("0.26 0.30 0.36 0.65", "0.8"),
        "mat_stone_a": ("0.92 0.46 0.16 1", "0.6"),
        "mat_stone_b": ("0.95 0.64 0.20 1", "0.6"),
    }
    for mname, (rgba, rough) in materials.items():
        ET.SubElement(asset, "material", {"name": mname, "rgba": rgba, "roughness": rough})

    worldbody = root.find("worldbody")
    assert worldbody is not None

    for g in worldbody.findall("geom"):
        if g.get("name") == "ground":
            g.set("condim", "3")
            g.set("friction", "0.8 0.005 0.0001")
            g.set("pos", "6 3 0")
            g.set("size", "20 18 0.1")
            g.set("group", "2")

    ET.SubElement(
        worldbody,
        "camera",
        {
            "name": "arena_overview",
            "pos": "4.0 -14.0 10.0",
            "xyaxes": "1 0 0 0 0.55 0.84",
            "fovy": "52",
        },
    )

    base_body = worldbody.find("body")
    insert_idx = list(worldbody).index(base_body) if base_body is not None else len(worldbody)

    if base_body is not None:
        ET.SubElement(
            base_body,
            "camera",
            {
                "name": "track_cam",
                "mode": "trackcom",
                "pos": "-1.25 -1.15 0.75",
                "xyaxes": "0.68 -0.73 0 0.30 0.28 0.91",
                "fovy": "52",
            },
        )
        ET.SubElement(
            base_body,
            "camera",
            {
                "name": "front_quarter_cam",
                "mode": "trackcom",
                "pos": "1.35 -1.15 0.65",
                "xyaxes": "0.65 0.76 0 -0.28 0.24 0.93",
                "fovy": "50",
            },
        )

    for b in tmap.boxes:
        if b.collidable:
            attrs = {
                "name": b.name,
                "type": "box",
                "pos": f"{b.cx:.5f} {b.cy:.5f} {b.cz:.5f}",
                "size": f"{b.hx:.5f} {b.hy:.5f} {b.hz:.5f}",
                "material": b.material,
                "condim": "3",
                "friction": "0.8 0.005 0.0001",
                "group": "2",
            }
        else:
            # Visual-only cap (2 mm thin plate sitting +1.5 mm above safety floor)
            cap_hz = 0.0015
            cap_cz = b.top_z + cap_hz
            attrs = {
                "name": b.name,
                "type": "box",
                "pos": f"{b.cx:.5f} {b.cy:.5f} {cap_cz:.5f}",
                "size": f"{b.hx:.5f} {b.hy:.5f} {cap_hz:.5f}",
                "material": b.material,
                "contype": "0",
                "conaffinity": "0",
                "group": "1",
            }
        if abs(b.pitch_y) > 1e-8:
            attrs["euler"] = f"0 {b.pitch_y:.6f} 0"
        geom_el = ET.Element("geom", attrs)
        worldbody.insert(insert_idx, geom_el)
        insert_idx += 1

    ET.indent(tree, space="  ")
    tree.write(xml_out, encoding="utf-8", xml_declaration=False)
    tmap.save_json(meta_out)
    return xml_out, meta_out, tmap


if __name__ == "__main__":
    xml_p, meta_p, tm = generate_arena_xml()
    print(f"Generated {xml_p} ({len(tm.boxes)} boxes, {len(tm.lanes)} lanes)")
    for ln in tm.lanes:
        print(f"  [{ln.name:18s}] y={ln.y_center:5.1f} spawn={ln.spawn_xyz} | {ln.notes}")
