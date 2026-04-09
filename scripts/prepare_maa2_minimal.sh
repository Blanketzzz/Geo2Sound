#!/usr/bin/env bash
set -euo pipefail

# Prepare a minimal MAA2 runtime tree for Geo2Sound.
# Usage:
#   bash scripts/prepare_maa2_minimal.sh /path/to/Make-An-Audio-2 /workspace/geo2sound/vendor/maa2_minimal

SRC="${1:-}"
DST="${2:-/workspace/geo2sound/vendor/maa2_minimal}"

if [ -z "$SRC" ]; then
  echo "Usage: $0 <maa2_source_root> [target_dir]"
  exit 1
fi

mkdir -p "$DST"

rm -rf "$DST/scripts" "$DST/ldm" "$DST/configs" "$DST/preprocess" "$DST/bigvgan"

# Minimal code/runtime subset used by scripts/gen_wav_batch.py
cp -a "$SRC/scripts" "$DST/"
cp -a "$SRC/ldm" "$DST/"
cp -a "$SRC/configs" "$DST/"
cp -a "$SRC/preprocess" "$DST/"

# Bundle compatible python bigvgan module to avoid env mismatch.
if [ -d "/workspace/sam3_env/lib/python3.13/site-packages/bigvgan" ]; then
  cp -a "/workspace/sam3_env/lib/python3.13/site-packages/bigvgan" "$DST/"
fi

# Keep checkpoint downloader as fallback when local links are unavailable.
if [ -e "$SRC/download_ckpts.py" ]; then
  cp -a "$SRC/download_ckpts.py" "$DST/"
fi

# Checkpoint directory (symlink when possible)
mkdir -p "$DST/useful_ckpts"
if [ -e "$SRC/useful_ckpts/maa2.ckpt" ]; then
  ln -sfn "$SRC/useful_ckpts/maa2.ckpt" "$DST/useful_ckpts/maa2.ckpt"
fi
if [ -e "$SRC/useful_ckpts/bigvgan" ]; then
  ln -sfn "$SRC/useful_ckpts/bigvgan" "$DST/useful_ckpts/bigvgan"
fi
if [ -e "$SRC/useful_ckpts/CLAP" ]; then
  ln -sfn "$SRC/useful_ckpts/CLAP" "$DST/useful_ckpts/CLAP"
fi

echo "Prepared minimal MAA2 runtime at: $DST"
