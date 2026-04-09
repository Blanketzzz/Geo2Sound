#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import librosa
import numpy as np
from PIL import Image
from scipy.ndimage import sobel
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoImageProcessor, AutoModel, ClapModel, ClapProcessor


class GeoProjectionMLP(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.0),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.0),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.net(x), dim=-1)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Geo2Sound inference core (geo features + geoalign selection)")
    sub = p.add_subparsers(dest="stage", required=True)

    p_geo = sub.add_parser("geo_features", help="Infer 5D geo indicators")
    p_geo.add_argument("--image_dir", type=str, required=True)
    p_geo.add_argument("--output_csv", type=str, required=True)
    p_geo.add_argument("--classifier_path", type=str, required=True)
    p_geo.add_argument("--dino_model", type=str, required=True)
    p_geo.add_argument("--device", type=str, default="cuda:0")
    p_geo.add_argument("--dino_k", type=int, default=8)
    p_geo.add_argument("--dino_iters", type=int, default=20)
    p_geo.add_argument("--dino_seed", type=int, default=42)
    p_geo.add_argument("--max_images", type=int, default=0)
    p_geo.add_argument("--min_cluster_area_ratio", type=float, default=0.01)

    p_sel = sub.add_parser("geoalign_select", help="Select best candidate by GeoAlign")
    p_sel.add_argument("--geo_model_ckpt", type=str, required=True)
    p_sel.add_argument("--geo_csv", type=str, required=True)
    p_sel.add_argument("--candidate_wav_dir", type=str, required=True)
    p_sel.add_argument("--group_regex", type=str, default=r"^(?P<key>.+)_seg\d+\.wav$")
    p_sel.add_argument("--clap_model_id", type=str, default="laion/clap-htsat-unfused")
    p_sel.add_argument("--target_sr", type=int, default=48000)
    p_sel.add_argument("--max_audio_seconds", type=float, default=10.0)
    p_sel.add_argument("--output_dir", type=str, required=True)
    p_sel.add_argument("--device", type=str, default="cuda")
    return p


def rgb_to_hsv(rgb: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    max_c = np.maximum(np.maximum(r, g), b)
    min_c = np.minimum(np.minimum(r, g), b)
    delta = max_c - min_c
    v = max_c
    s = np.where(max_c > 0, delta / (max_c + 1e-6), 0.0)
    h = np.zeros_like(r)
    mask = delta > 0
    mask_r = mask & (max_c == r)
    h_r = (g[mask_r] - b[mask_r]) / (delta[mask_r] + 1e-6)
    h[mask_r] = (60 * h_r + 360) % 360
    mask_g = mask & (max_c == g)
    h_g = (b[mask_g] - r[mask_g]) / (delta[mask_g] + 1e-6)
    h[mask_g] = (60 * (h_g + 2) + 360) % 360
    mask_b = mask & (max_c == b)
    h_b = (r[mask_b] - g[mask_b]) / (delta[mask_b] + 1e-6)
    h[mask_b] = (60 * (h_b + 4) + 360) % 360
    return h, s, v


def compute_edge_map(gray: np.ndarray) -> np.ndarray:
    sx = sobel(gray, axis=1)
    sy = sobel(gray, axis=0)
    edge = np.sqrt(sx**2 + sy**2)
    return edge / (edge.max() + 1e-6)


def kmeans_numpy(x: np.ndarray, k: int, iters: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = x.shape[0]
    idx = rng.choice(n, size=k, replace=False)
    centers = x[idx].copy()
    for _ in range(iters):
        dist = np.linalg.norm(x[:, None, :] - centers[None, :, :], axis=2)
        labels = dist.argmin(axis=1)
        for i in range(k):
            m = labels == i
            if m.sum() > 0:
                centers[i] = x[m].mean(axis=0)
    dist = np.linalg.norm(x[:, None, :] - centers[None, :, :], axis=2)
    return dist.argmin(axis=1)


def infer_geo_features(args: argparse.Namespace) -> None:
    image_dir = Path(args.image_dir)
    output_csv = Path(args.output_csv)
    classifier = joblib.load(args.classifier_path)

    processor = AutoImageProcessor.from_pretrained(args.dino_model, local_files_only=True)
    model = AutoModel.from_pretrained(
        args.dino_model,
        local_files_only=True,
        torch_dtype=(torch.float16 if "cuda" in args.device else torch.float32),
    ).to(args.device)
    model.eval()

    image_paths = sorted([*image_dir.glob("*.png"), *image_dir.glob("*.jpg"), *image_dir.glob("*.jpeg")])
    if args.max_images > 0:
        image_paths = image_paths[: args.max_images]
    if not image_paths:
        raise RuntimeError("No images found in image_dir.")

    rows = []
    for p in image_paths:
        rgb = np.asarray(Image.open(p).convert("RGB"), dtype=np.float32) / 255.0
        h, w, _ = rgb.shape

        image = Image.fromarray((rgb * 255).astype(np.uint8))
        inputs = processor(images=image, return_tensors="pt")
        inputs = {k: v.to(args.device) for k, v in inputs.items()}
        with torch.inference_mode():
            outputs = model(**inputs)
        patch_size = model.config.patch_size
        image_size = inputs["pixel_values"].shape[-2:]
        grid_h = image_size[0] // patch_size
        grid_w = image_size[1] // patch_size
        expected_patches = grid_h * grid_w
        total_tokens = outputs.last_hidden_state.shape[1]
        num_special_tokens = total_tokens - expected_patches
        patch_tokens = outputs.last_hidden_state[0, num_special_tokens:, :]
        feats = patch_tokens.reshape(grid_h, grid_w, -1).cpu().numpy()

        x = feats.reshape(-1, feats.shape[-1])
        x = x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-6)
        labels = kmeans_numpy(x, args.dino_k, args.dino_iters, args.dino_seed).reshape(grid_h, grid_w)
        label_img = Image.fromarray(labels.astype(np.uint8), mode="L").resize((w, h), resample=Image.NEAREST)
        labels = np.asarray(label_img)

        ratios = np.zeros(4, dtype=np.float64)
        kept = 0.0
        gray = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
        edge = compute_edge_map(gray)
        hh, ss, vv = rgb_to_hsv(rgb)

        feat_flat = feats.reshape(-1, feats.shape[-1])
        patch_h, patch_w = feats.shape[:2]
        for cid in range(args.dino_k):
            mask = labels == cid
            if not mask.any():
                continue
            area_ratio = float(mask.sum() / float(h * w))
            if area_ratio < args.min_cluster_area_ratio:
                continue
            patch_mask = np.asarray(
                Image.fromarray(mask.astype(np.uint8) * 255).resize((patch_w, patch_h), resample=Image.NEAREST)
            ) > 0
            if patch_mask.sum() == 0:
                continue
            dino_centroid = feat_flat[patch_mask.reshape(-1)].mean(axis=0).astype(np.float32)
            tab = np.array(
                [
                    area_ratio,
                    float(hh[mask].mean()),
                    float(ss[mask].mean()),
                    float(vv[mask].mean()),
                    float(rgb[..., 0][mask].mean()),
                    float(rgb[..., 1][mask].mean()),
                    float(rgb[..., 2][mask].mean()),
                    float(edge[mask].mean()),
                    float(gray[mask].std()),
                ],
                dtype=np.float32,
            )
            feat = np.concatenate([tab, dino_centroid], axis=0)
            prob = classifier.predict_proba(feat[None, :])[0]
            ratios += prob.astype(np.float64) * area_ratio
            kept += area_ratio

        if kept > 1e-12:
            ratios /= kept
        ratios = np.clip(ratios, 0.0, 1.0)
        r = ratios[ratios > 0]
        mix = 0.0 if r.size == 0 else float(-np.sum(r * np.log(r + 1e-9)))
        rows.append(
            {
                "image_path": p.name,
                "vegetation_coverage": float(ratios[0]),
                "water_ratio": float(ratios[1]),
                "builtup_ratio": float(ratios[2]),
                "road_density": float(ratios[3]),
                "landuse_mix": mix,
            }
        )

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "image_path",
                "vegetation_coverage",
                "water_ratio",
                "builtup_ratio",
                "road_density",
                "landuse_mix",
            ],
        )
        w.writeheader()
        w.writerows(rows)
    print(f"saved: {output_csv}")


def safe_norm(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    n = np.linalg.norm(x, axis=1, keepdims=True)
    n = np.maximum(n, eps)
    return x / n


def apply_target_transform(a_512: np.ndarray, target_transform: dict) -> np.ndarray:
    mode = target_transform.get("mode", "full")
    if mode == "full":
        return a_512.astype(np.float32)
    mean = np.array(target_transform["train_mean"], dtype=np.float32)[None, :]
    centered = a_512.astype(np.float32) - mean
    if mode == "centered":
        return safe_norm(centered).astype(np.float32)
    if mode == "pca":
        comps = np.array(target_transform["components"], dtype=np.float32)
        z = centered @ comps.T
        return safe_norm(z).astype(np.float32)
    raise ValueError(f"Unsupported target mode: {mode}")


def select_geoalign(args: argparse.Namespace) -> None:
    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    geo_map: Dict[str, np.ndarray] = {}
    with Path(args.geo_csv).open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            k = Path(row["image_path"]).stem
            geo_map[k] = np.array(
                [
                    float(row["vegetation_coverage"]),
                    float(row["water_ratio"]),
                    float(row["builtup_ratio"]),
                    float(row["road_density"]),
                    float(row["landuse_mix"]),
                ],
                dtype=np.float32,
            )

    regex = re.compile(args.group_regex)
    groups: Dict[str, List[Path]] = defaultdict(list)
    for p in sorted(Path(args.candidate_wav_dir).glob("*.wav")):
        m = regex.match(p.name)
        if m:
            groups[m.group("key")].append(p)
    keys = sorted([k for k in groups.keys() if k in geo_map])
    if not keys:
        raise RuntimeError("No valid key groups found for reranking.")

    ckpt = torch.load(args.geo_model_ckpt, map_location="cpu")
    state = ckpt.get("model_state") or ckpt.get("model_state_dict")
    if state is None:
        raise RuntimeError("Checkpoint missing model_state/model_state_dict.")
    # Backward-compatible dimension inference from state_dict.
    in_dim = int(state["net.0.weight"].shape[1])
    hidden_dim = int(state["net.0.weight"].shape[0])
    out_dim = int(state["net.6.weight"].shape[0])
    model = GeoProjectionMLP(in_dim, hidden_dim, out_dim)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    target_transform = ckpt.get("target_transform", {"mode": "full"})

    clap_processor = ClapProcessor.from_pretrained(args.clap_model_id)
    clap_model = ClapModel.from_pretrained(args.clap_model_id).to(device)
    clap_model.eval()

    rows = []
    with torch.no_grad():
        for key in keys:
            x = torch.from_numpy(geo_map[key][None, :]).to(device)
            pred = model(x).cpu().numpy()

            wavs = groups[key]
            audios = []
            for w in wavs:
                y, _ = librosa.load(str(w), sr=args.target_sr, mono=True)
                max_len = int(args.target_sr * args.max_audio_seconds)
                if y.shape[0] > max_len:
                    y = y[:max_len]
                elif y.shape[0] < max_len:
                    y = np.pad(y, (0, max_len - y.shape[0]), mode="constant")
                audios.append(y.astype(np.float32))

            # Newer transformers deprecates `audios` in favor of `audio`.
            inputs = clap_processor(audio=audios, sampling_rate=args.target_sr, return_tensors="pt", padding=True)
            inputs = {k: v.to(device) for k, v in inputs.items()}
            emb_out = clap_model.get_audio_features(**inputs)
            if isinstance(emb_out, torch.Tensor):
                emb = emb_out
            elif hasattr(emb_out, "audio_embeds") and emb_out.audio_embeds is not None:
                emb = emb_out.audio_embeds
            elif hasattr(emb_out, "pooler_output") and emb_out.pooler_output is not None:
                emb = emb_out.pooler_output
            else:
                raise RuntimeError("Unsupported CLAP audio output structure.")
            emb = F.normalize(emb, dim=-1).cpu().numpy()
            emb = apply_target_transform(emb, target_transform)
            scores = (pred @ emb.T).reshape(-1)
            best_i = int(np.argmax(scores))
            rows.append(
                {
                    "key": key,
                    "num_candidates": len(wavs),
                    "rerank_wav": str(wavs[best_i]),
                    "rerank_geoalign": float(scores[best_i]),
                }
            )

    out_csv = out_dir / "selection_summary.csv"
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["key", "num_candidates", "rerank_wav", "rerank_geoalign"])
        w.writeheader()
        w.writerows(rows)
    print(f"saved: {out_csv}")


def main() -> None:
    args = build_parser().parse_args()
    if args.stage == "geo_features":
        infer_geo_features(args)
    elif args.stage == "geoalign_select":
        select_geoalign(args)
    else:
        raise ValueError(f"Unsupported stage: {args.stage}")


if __name__ == "__main__":
    main()
