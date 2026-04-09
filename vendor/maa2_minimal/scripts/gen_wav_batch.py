#!/usr/bin/env python3
"""
Batch generate MAA2 audios from a text CSV. Loads model once, generates all candidates.
Used by evaluation/generate_and_rerank_maa2.py.
"""
import argparse
import csv
import hashlib
import os
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

# Run from Make-An-Audio-2 root
MAA2_ROOT = Path(__file__).resolve().parent.parent
MAA2_SCRIPTS = MAA2_ROOT / "scripts"
for p in [str(MAA2_ROOT), str(MAA2_SCRIPTS)]:
    if p not in sys.path:
        sys.path.insert(0, p)
os.chdir(MAA2_ROOT)

from gen_wav import initialize_model, gen_wav, SAMPLE_RATE
from bigvgan.models import VocoderBigVGAN


def deterministic_seed(key: str, cand_idx: int, seed_base: int) -> int:
    token = f"{seed_base}:{key}:cand{cand_idx}"
    digest = hashlib.sha256(token.encode("utf-8")).hexdigest()
    return int(digest[:8], 16) % (2**31 - 1)


def struct_prompt_heuristic(text: str) -> str:
    """Fallback struct prompt without ChatGPT. Format: <{text}& all>"""
    return f"<{text}& all>"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--text_csv", type=str, required=True)
    p.add_argument(
        "--candidate_text_csv",
        type=str,
        default="",
        help="Optional CSV mapping (key, candidate_idx) -> text. Columns: key,candidate_idx,text",
    )
    p.add_argument("--keys_file", type=str, default="")
    p.add_argument("--candidate_wav_dir", type=str, required=True)
    p.add_argument("--num_candidates", type=int, default=6)
    p.add_argument("--seed_base", type=int, default=3407)
    p.add_argument("--ddim_steps", type=int, default=100)
    p.add_argument("--duration", type=int, default=10)
    p.add_argument("--device", type=str, default="cuda:2")
    p.add_argument("--skip_existing", action="store_true")
    p.add_argument("--max_keys", type=int, default=0, help="0 = all")
    args = p.parse_args()

    # Load text map
    text_map = {}
    with open(args.text_csv, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            ds = row.get("dataset", "").strip()
            rid = row.get("id", "").strip()
            text = row.get("text", "").strip()
            if not rid or not text:
                continue
            stem = Path(rid).stem
            for k in ([f"{ds}_{stem}"] if ds else []) + [stem]:
                text_map[k] = text

    candidate_text_map = None
    if args.candidate_text_csv:
        candidate_text_map = {}
        with open(args.candidate_text_csv, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                key = (row.get("key") or "").strip()
                cand_idx = row.get("candidate_idx")
                text = (row.get("text") or "").strip()
                if not key or cand_idx is None or not text:
                    continue
                candidate_text_map[(key, int(cand_idx))] = text

    keys = sorted(text_map.keys())
    if candidate_text_map is not None:
        keys = sorted({k for (k, _) in candidate_text_map.keys()})
    if args.keys_file:
        with open(args.keys_file, "r", encoding="utf-8") as f:
            allowed = {line.strip() for line in f if line.strip()}
        keys = [k for k in keys if k in allowed]
    if args.max_keys > 0:
        keys = keys[: args.max_keys]

    cand_dir = Path(args.candidate_wav_dir)
    cand_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading MAA2 model on {args.device}...")
    sampler = initialize_model(
        "configs/text2audio-ConcatDiT-ae1dnat_Skl20d2_struct2MLPanylen.yaml",
        "useful_ckpts/maa2.ckpt",
        device=args.device,
    )
    vocoder = VocoderBigVGAN("useful_ckpts/bigvgan", device=args.device)

    total = len(keys) * args.num_candidates
    done = 0
    for key in keys:
        for j in range(args.num_candidates):
            out_wav = cand_dir / f"{key}_seg{j}.wav"
            if args.skip_existing and out_wav.exists():
                done += 1
                if done % 50 == 0 or done == total:
                    print(f"[generate] {done}/{total}")
                continue

            seed = deterministic_seed(key, j, args.seed_base)
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
            np.random.seed(seed)

            try:
                if candidate_text_map is not None:
                    if (key, j) not in candidate_text_map:
                        raise KeyError(f"Missing (key={key}, candidate_idx={j}) in --candidate_text_csv")
                    text = candidate_text_map[(key, j)]
                else:
                    text = text_map[key]

                struct = struct_prompt_heuristic(text)
                wav_list = gen_wav(
                    sampler,
                    vocoder,
                    prompt=text,
                    struct_prompt=struct,
                    ddim_steps=args.ddim_steps,
                    scale=3.0,
                    duration=args.duration,
                    n_samples=1,
                    device=args.device,
                )
                wav = np.asarray(wav_list[0]).squeeze().astype(np.float32)
                target_len = int(SAMPLE_RATE * args.duration)
                if len(wav) > target_len:
                    wav = wav[:target_len]
                elif len(wav) < target_len:
                    wav = np.pad(wav, (0, target_len - len(wav)), mode="constant", constant_values=0)
                sf.write(str(out_wav), wav, SAMPLE_RATE)
            except Exception as e:
                print(f"[error] {key} seg{j}: {e}")

            done += 1
            if done % 20 == 0 or done == total:
                print(f"[generate] {done}/{total}")

    print("Done.")


if __name__ == "__main__":
    main()
