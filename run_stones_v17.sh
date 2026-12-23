#!/usr/bin/env bash
set -euo pipefail

cd ~/projects/bumi_parkour_ws
PY=/home/cq/miniconda3/envs/bumi_rl/bin/python

echo "=== Stage v17: stage5_stones_v17_flat_stride (1000 iters from v16_bullseye/model_1499.pt) ==="
$PY -u bumi_sim/terrain_parkour/train_parkour.py \
  --stage stones_curriculum \
  --max-difficulty 3 \
  --device cuda \
  --workers 8 \
  --envs-per-worker 12 \
  --steps-per-env 64 \
  --iterations 1000 \
  --save-interval 250 \
  --init-policy bumi_sim/terrain_parkour/runs/stage5_stones_v16_bullseye/model_1499.pt \
  --init-std 0.16 \
  --lr 5.0e-5 \
  --desired-kl 0.008 \
  --entropy-coef 0.0005 \
  --amp-lerp 0.78 \
  --amp-coef 1.0 \
  --use-symmetry \
  --run-name stage5_stones_v17_flat_stride

echo "=== ALL DONE: stage5_stones_v17_flat_stride ==="
