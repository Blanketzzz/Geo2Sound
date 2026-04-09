# Geo2Sound Inference Package (MAA2)

This project packages the full Geo2Sound inference pipeline for one remote sensing image:

1. satellite image -> GPT caption
2. semantic hypothesis expansion
3. MAA2 multi-candidate generation
4. GeoAlign reranking
5. final audio export

No evaluation module is included.

## Output Policy (Minimal)

By default, each run keeps only **two explicit output files**:

- `<key>_description.txt`
- `<key>_final.wav`

All intermediate files are written to a temporary directory and removed automatically.
If you need debugging artifacts, run with `--keep_intermediate`.

## Project Layout

- `run_infer.py`: one-command entrypoint
- `geo2sound/`: orchestration and runtime modules
- `inference/inference_core.py`: merged inference-only backend
- `vendor/maa2_minimal/`: embedded MAA2 minimal runtime snapshot
- `weights/`: local model assets and links
- `examples/`: sample input images
- `outputs/`: final results

## One-Time Setup

### 1) Create/activate environment

```bash
python3 -m venv /workspace/geo2sound/.venv_clean
source /workspace/geo2sound/.venv_clean/bin/activate
python -m pip install --upgrade pip
python -m pip install -r /workspace/geo2sound/requirements.txt
```

### 2) Prepare embedded MAA2 runtime snapshot

```bash
bash /workspace/geo2sound/scripts/prepare_maa2_minimal.sh \
  /workspace/Make-An-Audio-2 \
  /workspace/geo2sound/vendor/maa2_minimal
```

### 3) Prepare weights

```bash
bash /workspace/geo2sound/scripts/setup_weights.sh
```

## API Key Configuration

You can export environment variables:

```bash
export LINKAPI_API_KEY="your_key"
export LINKAPI_BASE_URL="https://api.linkapi.org/v1"
```

Or put them in `geo2sound/.env`.

Key lookup order:

1. `LINKAPI_API_KEY`
2. `OPENAI_API_KEY`
3. `GEMINI_API_KEY`

Base URL lookup order:

1. `LINKAPI_BASE_URL`
2. `OPENAI_BASE_URL`
3. `--llm_base_url` argument

## Run

```bash
/workspace/geo2sound/.venv_clean/bin/python /workspace/geo2sound/run_infer.py \
  --image_path /workspace/geo2sound/examples/241106.png \
  --output_root /workspace/geo2sound/outputs \
  --num_candidates 6 \
  --device cuda:0
```

Optional debug mode:

```bash
/workspace/geo2sound/.venv_clean/bin/python /workspace/geo2sound/run_infer.py \
  --image_path /workspace/geo2sound/examples/241106.png \
  --output_root /workspace/geo2sound/outputs \
  --num_candidates 6 \
  --device cuda:0 \
  --keep_intermediate
```
