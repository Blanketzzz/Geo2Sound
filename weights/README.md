This directory stores symlinks to required checkpoints and model assets.

Create/update links with:

```bash
bash /workspace/geo2sound/scripts/setup_weights.sh
```

Required links:

- `geo2acoustic_projection_main.pt`
- `cluster_classifier_rf.joblib`
- `dinov3-vitl16-pretrain-sat493m`

Optional links:

- `maa2.ckpt`
- `bigvgan`
- `CLAP`
