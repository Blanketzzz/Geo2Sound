from __future__ import annotations

import csv
import json
import shutil
import subprocess
import tempfile
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List

from .config import PipelineConfig
from .llm_utils import generate_base_caption, generate_semantic_hypotheses
from .maa2_runtime import ensure_maa2_checkpoints, resolve_maa2_root


def _run(cmd: List[str], cwd: Path | None = None) -> None:
    subprocess.run(cmd, cwd=str(cwd) if cwd else None, check=True)


def _ensure_inputs(cfg: PipelineConfig) -> None:
    project_root = cfg.inference_root.parent
    maa2_root = resolve_maa2_root(project_root)
    ensure_maa2_checkpoints(maa2_root, project_root / "weights")
    required_paths = [
        cfg.python_bin,
        cfg.inference_root / "inference_core.py",
        maa2_root / "scripts" / "gen_wav_batch.py",
        maa2_root / "bigvgan" / "models.py",
        cfg.geo_projection_ckpt,
        cfg.cluster_classifier,
        cfg.dino_model,
    ]
    missing = [str(p) for p in required_paths if not Path(p).exists()]
    if missing:
        raise FileNotFoundError("Missing required files:\n" + "\n".join(missing))


def _timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _write_text_csv(path: Path, key: str, text: str) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["dataset", "id", "text"])
        writer.writeheader()
        writer.writerow({"dataset": "custom", "id": key, "text": text})


def _write_candidate_csv(path: Path, key: str, hypotheses: List[str], num_candidates: int) -> Dict[int, str]:
    assigned: Dict[int, str] = {}
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["key", "candidate_idx", "text"])
        writer.writeheader()
        for i in range(num_candidates):
            text = hypotheses[i % len(hypotheses)]
            assigned[i] = text
            writer.writerow({"key": key, "candidate_idx": i, "text": text})
    return assigned


def _write_keys_file(path: Path, key: str) -> None:
    path.write_text(f"{key}\n", encoding="utf-8")


def _read_selected_wav(selection_csv: Path, key: str) -> Path:
    with selection_csv.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("key") == key:
                rerank_wav = (row.get("rerank_wav") or "").strip()
                if rerank_wav:
                    return Path(rerank_wav)
    raise RuntimeError(f"Cannot find rerank_wav for key={key} in {selection_csv}")


def run_single_image_pipeline(
    image_path: Path,
    output_root: Path,
    cfg: PipelineConfig,
    num_candidates: int,
    device: str,
    keep_intermediate: bool = False,
) -> Dict[str, str]:
    _ensure_inputs(cfg)
    project_root = cfg.inference_root.parent
    if not image_path.exists():
        raise FileNotFoundError(f"Input image not found: {image_path}")

    key = image_path.stem
    run_id = f"{key}_{_timestamp()}"
    result_dir = output_root / run_id
    result_dir.mkdir(parents=True, exist_ok=True)

    if keep_intermediate:
        temp_root = result_dir / "intermediate"
        temp_root.mkdir(parents=True, exist_ok=True)
        temp_ctx = None
    else:
        temp_ctx = tempfile.TemporaryDirectory(prefix=f"geo2sound_{key}_")
        temp_root = Path(temp_ctx.name)

    work_dir = temp_root / "work"
    input_dir = work_dir / "input_image"
    input_dir.mkdir(parents=True, exist_ok=True)

    local_img = input_dir / image_path.name
    if local_img.exists():
        local_img.unlink()
    try:
        local_img.symlink_to(image_path.resolve())
    except Exception:
        shutil.copy2(image_path, local_img)

    # Step 1: GPT base caption
    c0 = generate_base_caption(
        image_path=local_img,
        model=cfg.llm_model,
        base_url=cfg.llm_base_url,
    )

    # Step 2: semantic hypothesis expansion (ours)
    hypotheses = generate_semantic_hypotheses(
        c0=c0,
        model=cfg.llm_model,
        base_url=cfg.llm_base_url,
    )

    # Step 3: infer 5D geo indicators for this image
    geo_csv = work_dir / "geo_indicators_single.csv"
    infer_cmd = [
        str(cfg.python_bin),
        str(cfg.inference_root / "inference_core.py"),
        "geo_features",
        "--image_dir",
        str(input_dir),
        "--output_csv",
        str(geo_csv),
        "--classifier_path",
        str(cfg.cluster_classifier),
        "--dino_model",
        str(cfg.dino_model),
        "--device",
        device,
        "--dino_k",
        str(cfg.dino_k),
        "--dino_iters",
        str(cfg.dino_iters),
        "--dino_seed",
        str(cfg.dino_seed),
        "--max_images",
        "1",
    ]
    _run(infer_cmd, cwd=project_root)

    # Step 4: prepare generation inputs
    text_csv = work_dir / "text_single.csv"
    candidate_text_csv = work_dir / "candidate_texts.csv"
    keys_file = work_dir / "keys.txt"
    _write_text_csv(text_csv, key=key, text=c0)
    assigned = _write_candidate_csv(
        candidate_text_csv,
        key=key,
        hypotheses=hypotheses,
        num_candidates=num_candidates,
    )
    _write_keys_file(keys_file, key=key)

    maa2_root = resolve_maa2_root(project_root)
    ensure_maa2_checkpoints(maa2_root, project_root / "weights")

    # Step 5a: MAA2 candidate generation
    candidate_wav_dir = temp_root / "candidates"
    rerank_dir = temp_root / "rerank"
    gen_cmd = [
        str(cfg.python_bin),
        str(maa2_root / "scripts" / "gen_wav_batch.py"),
        "--text_csv",
        str(text_csv),
        "--candidate_wav_dir",
        str(candidate_wav_dir),
        "--candidate_text_csv",
        str(candidate_text_csv),
        "--keys_file",
        str(keys_file),
        "--num_candidates",
        str(num_candidates),
        "--seed_base",
        str(cfg.seed_base),
        "--duration",
        str(cfg.target_seconds),
        "--device",
        device,
    ]
    _run(gen_cmd, cwd=maa2_root)

    # Step 5b: GeoAlign rerank
    rerank_cmd = [
        str(cfg.python_bin),
        str(cfg.inference_root / "inference_core.py"),
        "geoalign_select",
        "--geo_model_ckpt",
        str(cfg.geo_projection_ckpt),
        "--geo_csv",
        str(geo_csv),
        "--candidate_wav_dir",
        str(candidate_wav_dir),
        "--group_regex",
        r"^(?P<key>.+)_seg\d+\.wav$",
        "--clap_model_id",
        cfg.clap_model_id,
        "--output_dir",
        str(rerank_dir),
        "--device",
        ("cuda" if "cuda" in device else device),
    ]
    _run(rerank_cmd, cwd=project_root)

    selection_csv = rerank_dir / "selection_summary.csv"
    selected_wav = _read_selected_wav(selection_csv, key=key)
    final_wav = result_dir / f"{key}_final.wav"
    shutil.copy2(selected_wav, final_wav)

    # Keep only one plain-text description for final delivery.
    description_path = result_dir / f"{key}_description.txt"
    description_path.write_text(hypotheses[0].strip() + "\n", encoding="utf-8")

    if keep_intermediate:
        trace = {
            "input_image": str(image_path),
            "result_dir": str(result_dir),
            "selected_candidate_wav": str(selected_wav),
            "selection_csv": str(selection_csv),
            "assigned_candidates": {str(k): v for k, v in assigned.items()},
            "config": {k: str(v) if isinstance(v, Path) else v for k, v in asdict(cfg).items()},
            "runtime": {"device": device, "num_candidates": num_candidates},
        }
        (result_dir / "trace.json").write_text(json.dumps(trace, ensure_ascii=False, indent=2), encoding="utf-8")

    if temp_ctx is not None:
        temp_ctx.cleanup()

    return {
        "result_dir": str(result_dir),
        "final_wav": str(final_wav),
        "description_txt": str(description_path),
    }
