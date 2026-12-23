# Noetix Bumi 21-DOF Complex-Terrain Parkour RL (MuJoCo + RSL-RL AMPPPO)

松延动力小布米（**Noetix Bumi**, 21-DOF, 98 cm, 17 kg）复杂地形行走与越障强化学习项目。基于 **MuJoCo** 与 **RSL-RL AMPPPO** 构建「平地 + 梅花桩」与「三级斜坡 + 两级楼梯」双专家策略体系，在 **50.5 m 连续全地形直线路**上通过 `0.30 s` 线性动作交叉淡化无缝衔接，实现 **6333 步、0 重置、0 摔倒一次通关**。

## 核心成果

- **50.5 m 全地形直线路一次通关**：平地（3.0 m）→ L1–L3 梅花桩（35 cm 真实深坑）→ 2.8 m 过渡平地（`x = 13.20 m` 切换）→ `6° / 11° / 15°` 三级上下坡 → `6×8 cm` & `6×12 cm` 两级上下楼梯 → 终点（`x = 50.50 m`），单次连续运行 `6333 steps`（`127.7 s @ 25 fps`）无姿态重置。
- **平地 + 梅花桩专家 (`stage5_stones_v17_flat_stride/model_999.pt`)**：
  - `428-dim` Actor（`5×71` 本体历史 + `13×5` 宽视野高度扫描 `x ∈ [-0.25, +0.95] m` + `8-dim` 前瞻桩位特征）与 `155-dim` 非对称 Critic。
  - 从侧推抗扰 SOTA 权重热启动，结合 BeamDojo 虚拟坑→真实坑课程、脚底中心前偏 `+2.75 cm` 几何修正、双高斯靶心落脚奖励、平地抗小碎步腾空时间激励（`>0.22 s` 奖励 / `<0.20 s` 惩罚）与左右镜像对称增强。
  - 训练收敛 `Mean reward = 175.50`，`0.50 m/s` 平地行走 `Pitch = -0.1°`，L1–L3 真实深坑 `5/5 DONE`，L3 首桩落脚中心误差 `2.5 cm`（全程 `2.5–5.8 cm`）。
- **斜坡 + 楼梯专家 (`stage3_stairs_v13_smooth_dn/model_299.pt`)**：
  - `400-dim` Actor（`5×71` 本体历史 + `9×5` 局部高度扫描 `x ∈ [-0.25, +0.55] m`）与 `135-dim` Critic。
  - 经 `6° / 11° / 15°` 斜坡课程预训练后过渡至 `6×8 cm` 与 `6×12 cm` 楼梯（踏面 `30 cm`），引入 15 点脚底悬空惩罚与立面撞击惩罚。
- **渲染质量修复**：修复 `bumi.xml` 原生 `ground` 与自定义地面在 `z = 0` 重叠引发的 OpenGL Z-fighting 背景闪烁。

## 目录结构

```text
terrain_parkour/
├── parkour_env.py                  # 复杂地形 MuJoCo RL 环境、课程调度与奖励函数
├── terrain_builder.py              # 梅花桩 / 斜坡 / 楼梯参数化地形生成器
├── height_scanner.py               # 13×5 宽视野与 9×5 局部高度扫描模块
├── parkour_symmetry.py             # 左右镜像对称数据增强
├── train_parkour.py                # RSL-RL AMPPPO 训练入口
├── eval_parkour.py                 # 分地形基准评测脚本
├── demo_straight_road.py           # 50.5 m 全地形直线路双专家切换与视频录制
├── record_video.py                 # 单地形策略视频录制工具
├── viz_terrain.py                  # 地形与高度扫描可视化工具
├── diag_*.py                       # 平地 / 梅花桩 / 斜坡 / 楼梯专项诊断脚本
├── run_stones_v17.sh               # 最终平地+梅花桩专家训练脚本
├── assets/                         # 生成的竞技场 XML 与元数据
├── runs/                           # 归档的双最终策略权重
│   ├── stage5_stones_v17_flat_stride/model_999.pt
│   └── stage3_stairs_v13_smooth_dn/model_299.pt
├── outputs/                        # 全程 50.5 m 演示视频与地形总览图
│   ├── bumi_full_straight_road.mp4
│   ├── arena_overview.png
│   └── stones_and_heightscan.png
└── 小布米复杂地形行走与越障项目说明.docx  # 完整项目技术说明文档
```

## 快速开始

### 1. 运行 50.5 m 全地形直线路演示并录制视频

```bash
python demo_straight_road.py \
  --stones-ckpt runs/stage5_stones_v17_flat_stride/model_999.pt \
  --stairs-ckpt runs/stage3_stairs_v13_smooth_dn/model_299.pt \
  --out outputs/bumi_full_straight_road.mp4
```

### 2. 分阶段基准评测

```bash
python eval_parkour.py --ckpt runs/stage5_stones_v17_flat_stride/model_999.pt --mode stones
python eval_parkour.py --ckpt runs/stage3_stairs_v13_smooth_dn/model_299.pt --mode stairs
```

### 3. 训练复现

```bash
bash run_stones_v17.sh
```

## 关联项目

- 基础平地行走与侧推抗扰策略：[bumi-amp-lateral-push-recovery](https://github.com/chenhoucheng/bumi-amp-lateral-push-recovery)
- 个人机器人项目主页：[chenhoucheng.github.io](https://chenhoucheng.github.io)
