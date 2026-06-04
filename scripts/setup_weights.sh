#!/usr/bin/env bash
set -euo pipefail

ROOT="/workspace/geo2sound"
W="$ROOT/weights"
mkdir -p "$W"

# GeoAlign projection + RF classifier are committed to the repo.
# Only fall back to local symlinks if the file is somehow missing
# (e.g. partial clone) and a private cache exists at the legacy path.
if [ ! -e "$W/geo2acoustic_projection_main.pt" ] && \
   [ -e "/workspace/evaluation/geo2acoustic_runs/run_pca32_autoext/geo2acoustic_projection_main.pt" ]; then
  ln -sfn "/workspace/evaluation/geo2acoustic_runs/run_pca32_autoext/geo2acoustic_projection_main.pt" "$W/geo2acoustic_projection_main.pt"
fi
if [ ! -e "$W/cluster_classifier_rf.joblib" ] && \
   [ -e "/workspace/evaluation/geo2acoustic_runs/pseudo_cluster_quick_run1/cluster_classifier_rf.joblib" ]; then
  ln -sfn "/workspace/evaluation/geo2acoustic_runs/pseudo_cluster_quick_run1/cluster_classifier_rf.joblib" "$W/cluster_classifier_rf.joblib"
fi

# DINOv3-Sat ViT-L/16: link to local HuggingFace cache if available;
# otherwise the user must download it manually
# (see README -- weights/dinov3-vitl16-pretrain-sat493m).
if [ ! -e "$W/dinov3-vitl16-pretrain-sat493m" ] && \
   [ -e "/root/.cache/modelscope/hub/models/facebook/dinov3-vitl16-pretrain-sat493m" ]; then
  ln -sfn "/root/.cache/modelscope/hub/models/facebook/dinov3-vitl16-pretrain-sat493m" "$W/dinov3-vitl16-pretrain-sat493m"
fi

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
