"""Exact Left-Right Mirror Symmetry Augmentation for Noetix Bumi 21-DoF Stepping Stones (v10).

Mirrors:
- Policy obs (428 = 355 proprioception history + 65 height scan 13x5 + 8 stone 2-step lookahead)
- Critic obs (155 = 80 base privileged + 65 clean height scan 13x5 + 10 terrain privileged)
- Actions (21 DoF)
"""
from __future__ import annotations

import torch
from tensordict import TensorDict

# ISAACLAB_JOINT_NAMES (21 DoF):
#  0:l_leg_pitch  1:r_leg_pitch  2:waist_yaw    3:l_leg_roll   4:r_leg_roll
#  5:l_arm_pitch  6:r_arm_pitch  7:l_leg_yaw    8:r_leg_yaw    9:l_arm_roll
# 10:r_arm_roll  11:l_knee_pitch 12:r_knee_pitch 13:l_arm_yaw  14:r_arm_yaw
# 15:l_ankle_pitch 16:r_ankle_pitch 17:l_elbow_pitch 18:r_elbow_pitch
# 19:l_ankle_roll 20:r_ankle_roll
JOINT_MIRROR_PERM = [
    1, 0, 2, 4, 3,
    6, 5, 8, 7, 10,
    9, 12, 11, 14, 13,
    16, 15, 18, 17,
    20, 19,
]
JOINT_MIRROR_SIGN = [
    1.0, 1.0, -1.0, -1.0, -1.0,
    1.0, 1.0, -1.0, -1.0, -1.0,
    -1.0, 1.0, 1.0, -1.0, -1.0,
    1.0, 1.0, 1.0, 1.0,
    -1.0, -1.0,
]

HSCAN_NX = 13
HSCAN_NY = 5
HSCAN_DIM = HSCAN_NX * HSCAN_NY  # 65


def _build_frame71_perm_sign() -> tuple[list[int], list[float]]:
    perm = list(range(8))
    # cmd(vx, vy, wz), ang_vel(wx, wy, wz), rp(roll, pitch)
    sign = [1.0, -1.0, -1.0, -1.0, 1.0, -1.0, -1.0, 1.0]
    for block_offset in (8, 29, 50):
        perm.extend([block_offset + p for p in JOINT_MIRROR_PERM])
        sign.extend(JOINT_MIRROR_SIGN)
    return perm, sign


def _build_hscan_perm_sign(offset: int, nx: int = HSCAN_NX, ny: int = HSCAN_NY) -> tuple[list[int], list[float]]:
    """Mirror a row-major (nx, ny) height scan along the lateral Y axis."""
    perm = []
    for ix in range(nx):
        for iy in range(ny):
            mirror_iy = ny - 1 - iy
            perm.append(offset + ix * ny + mirror_iy)
    sign = [1.0] * (nx * ny)
    return perm, sign


_F71_PERM, _F71_SIGN = _build_frame71_perm_sign()

# Policy obs (428): 5 frames x 71 = 355 + 65 height scan (355..419) + 8 stone lookahead (420..427)
#   420: m_active (+), 421: req_leg_side (-), 422..424: (dx1, dy1, dz1) (+,-,+), 425..427: (dx2, dy2, dz2) (+,-,+)
_POL_PERM: list[int] = []
_POL_SIGN: list[float] = []
for _h in range(5):
    _POL_PERM.extend([_h * 71 + p for p in _F71_PERM])
    _POL_SIGN.extend(_F71_SIGN)
_hs_p, _hs_s = _build_hscan_perm_sign(355, nx=HSCAN_NX, ny=HSCAN_NY)
_POL_PERM.extend(_hs_p)
_POL_SIGN.extend(_hs_s)
_la_off = 355 + HSCAN_DIM  # 420
_POL_PERM.extend([_la_off + k for k in range(8)])
_POL_SIGN.extend([1.0, -1.0, 1.0, -1.0, 1.0, 1.0, -1.0, 1.0])

# Critic obs (155):
#   0..70:   frame71
#   71..73:  base_lin_vel (vx, vy, vz) -> (+, -, +)
#   74..75:  contacts (L, R) -> swap
#   76:      base_z_rel -> (+)
#   77..79:  reserved (0, 0, 0) -> (+, -, -)
#   80..144: clean height scan (65) -> Y-flip
#   145..146: foot_clearance (L, R) -> swap
#   147..148: foot_overhang (L, R) -> swap
#   149..151: next_stone_1_rel (dx, dy, dz) -> (+, -, +)
#   152..154: next_stone_2_rel (dx, dy, dz) -> (+, -, +)
_CRI_PERM = list(_F71_PERM) + [71, 72, 73, 75, 74, 76, 77, 78, 79]
_CRI_SIGN = list(_F71_SIGN) + [1.0, -1.0, 1.0, 1.0, 1.0, 1.0, 1.0, -1.0, -1.0]
_chs_p, _chs_s = _build_hscan_perm_sign(80, nx=HSCAN_NX, ny=HSCAN_NY)
_CRI_PERM.extend(_chs_p)
_CRI_SIGN.extend(_chs_s)
_ct_off = 80 + HSCAN_DIM  # 145
_CRI_PERM.extend([
    _ct_off + 1, _ct_off + 0,
    _ct_off + 3, _ct_off + 2,
    _ct_off + 4, _ct_off + 5, _ct_off + 6,
    _ct_off + 7, _ct_off + 8, _ct_off + 9,
])
_CRI_SIGN.extend([1.0, 1.0, 1.0, 1.0, 1.0, -1.0, 1.0, 1.0, -1.0, 1.0])

_CACHE: dict[torch.device, tuple[torch.Tensor, ...]] = {}


def _get_tensors(device: torch.device):
    if device not in _CACHE:
        _CACHE[device] = (
            torch.tensor(JOINT_MIRROR_PERM, dtype=torch.long, device=device),
            torch.tensor(JOINT_MIRROR_SIGN, dtype=torch.float32, device=device),
            torch.tensor(_POL_PERM, dtype=torch.long, device=device),
            torch.tensor(_POL_SIGN, dtype=torch.float32, device=device),
            torch.tensor(_CRI_PERM, dtype=torch.long, device=device),
            torch.tensor(_CRI_SIGN, dtype=torch.float32, device=device),
        )
    return _CACHE[device]


def parkour_symmetry_aug(obs: TensorDict | None = None, actions: torch.Tensor | None = None, env=None):
    """RSL-RL data_augmentation_func returning [original, mirrored] along batch dim."""
    obs_aug = None
    if obs is not None:
        dev = obs["policy"].device
        _, _, pol_p, pol_s, cri_p, cri_s = _get_tensors(dev)
        pol = obs["policy"]
        pol_m = pol[:, pol_p] * pol_s
        aug_dict = {"policy": torch.cat([pol, pol_m], dim=0)}
        if "critic" in obs.keys():
            cri = obs["critic"]
            cri_m = cri[:, cri_p] * cri_s
            aug_dict["critic"] = torch.cat([cri, cri_m], dim=0)
        obs_aug = TensorDict(aug_dict, batch_size=[pol.shape[0] * 2], device=dev)

    act_aug = None
    if actions is not None:
        dev = actions.device
        j_p, j_s, _, _, _, _ = _get_tensors(dev)
        act_m = actions[:, j_p] * j_s
        act_aug = torch.cat([actions, act_m], dim=0)

    return obs_aug, act_aug
