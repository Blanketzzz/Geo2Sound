from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass
class PipelineConfig:
    # Internal inference scripts
    inference_root: Path = PROJECT_ROOT / "inference"
    vendor_root: Path = PROJECT_ROOT / "vendor"
    python_bin: Path = Path("/workspace/sam3_env/bin/python")

    # Model assets
    geo_projection_ckpt: Path = PROJECT_ROOT / "weights" / "geo2acoustic_projection_main.pt"
    cluster_classifier: Path = PROJECT_ROOT / "weights" / "cluster_classifier_rf.joblib"
    dino_model: Path = PROJECT_ROOT / "weights" / "dinov3-vitl16-pretrain-sat493m"

    # LLM defaults
    llm_model: str = "gemini-2.5-flash"
    llm_base_url: str = "https://api.linkapi.org/v1"
    clap_model_id: str = "laion/clap-htsat-unfused"

    # Runtime defaults
    target_seconds: int = 10
    num_candidates: int = 6
    seed_base: int = 3407
    dino_k: int = 8
    dino_iters: int = 20
    dino_seed: int = 42
