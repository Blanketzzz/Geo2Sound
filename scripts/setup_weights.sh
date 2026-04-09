#!/usr/bin/env bash
set -euo pipefail

ROOT="/workspace/geo2sound"
W="$ROOT/weights"
mkdir -p "$W"

ln -sfn "/workspace/evaluation/geo2acoustic_runs/run_pca32_autoext/geo2acoustic_projection_main.pt" "$W/geo2acoustic_projection_main.pt"
ln -sfn "/workspace/evaluation/geo2acoustic_runs/pseudo_cluster_quick_run1/cluster_classifier_rf.joblib" "$W/cluster_classifier_rf.joblib"
ln -sfn "/root/.cache/modelscope/hub/models/facebook/dinov3-vitl16-pretrain-sat493m" "$W/dinov3-vitl16-pretrain-sat493m"

# Optional MAA2 local cache links (if local MAA2 exists)
if [ -e "/workspace/Make-An-Audio-2/useful_ckpts/maa2.ckpt" ]; then
  ln -sfn "/workspace/Make-An-Audio-2/useful_ckpts/maa2.ckpt" "$W/maa2.ckpt"
fi
if [ -e "/workspace/Make-An-Audio-2/useful_ckpts/bigvgan" ]; then
  ln -sfn "/workspace/Make-An-Audio-2/useful_ckpts/bigvgan" "$W/bigvgan"
fi
if [ -e "/workspace/Make-An-Audio-2/useful_ckpts/CLAP" ]; then
  ln -sfn "/workspace/Make-An-Audio-2/useful_ckpts/CLAP" "$W/CLAP"
fi

echo "weights links ready in $W"
