#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from geo2sound.config import PipelineConfig
from geo2sound.runner import run_single_image_pipeline


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Geo2Sound one-image inference pipeline (MAA2 + GeoAlign)")
    p.add_argument("--image_path", type=str, required=True, help="Input remote sensing image path")
    p.add_argument("--output_root", type=str, default="/workspace/geo2sound/outputs")
    p.add_argument("--num_candidates", type=int, default=6, help="Number of MAA2 candidates")
    p.add_argument("--device", type=str, default="cuda:0", help="Inference device, e.g., cuda:0 or cpu")
    p.add_argument("--llm_model", type=str, default="gemini-2.5-flash")
    p.add_argument("--llm_base_url", type=str, default="https://api.linkapi.org/v1")
    p.add_argument("--keep_intermediate", action="store_true", help="Keep intermediate files for debugging")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = PipelineConfig(
        llm_model=args.llm_model,
        llm_base_url=args.llm_base_url,
        python_bin=Path(sys.executable),
    )
    result = run_single_image_pipeline(
        image_path=Path(args.image_path),
        output_root=Path(args.output_root),
        cfg=cfg,
        num_candidates=args.num_candidates,
        device=args.device,
        keep_intermediate=args.keep_intermediate,
    )
    print(f"Description saved: {result['description_txt']}")
    print(f"Final audio saved: {result['final_wav']}")


if __name__ == "__main__":
    main()
