from __future__ import annotations

import subprocess
from pathlib import Path


def _run(cmd: list[str], cwd: Path | None = None) -> None:
    subprocess.run(cmd, cwd=str(cwd) if cwd else None, check=True)


def resolve_maa2_root(project_root: Path) -> Path:
    local_minimal = project_root / "vendor" / "maa2_minimal"
    if (local_minimal / "scripts" / "gen_wav_batch.py").exists():
        return local_minimal

    raise RuntimeError(
        "Embedded MAA2 runtime not found at 'vendor/maa2_minimal'. "
        "Please build it once using scripts/prepare_maa2_minimal.sh."
    )


def ensure_maa2_checkpoints(maa2_root: Path, project_weights_dir: Path) -> None:
    ckpt = maa2_root / "useful_ckpts" / "maa2.ckpt"
    bigvgan = maa2_root / "useful_ckpts" / "bigvgan"
    clap = maa2_root / "useful_ckpts" / "CLAP"
    if ckpt.exists() and bigvgan.exists() and clap.exists():
        return

    # Prefer project-local prepared weights first.
    src_ckpt = project_weights_dir / "maa2.ckpt"
    src_bigvgan = project_weights_dir / "bigvgan"
    src_clap = project_weights_dir / "CLAP"
    if src_ckpt.exists() and src_bigvgan.exists() and src_clap.exists():
        (maa2_root / "useful_ckpts").mkdir(parents=True, exist_ok=True)
        if not ckpt.exists():
            ckpt.symlink_to(src_ckpt.resolve())
        if not bigvgan.exists():
            bigvgan.symlink_to(src_bigvgan.resolve())
        if not clap.exists():
            clap.symlink_to(src_clap.resolve())
        return

    # Fallback to MAA2 official download script inside embedded runtime.
    download_script = maa2_root / "download_ckpts.py"
    if not download_script.exists():
        raise RuntimeError("Cannot find MAA2 checkpoints and download_ckpts.py is missing.")
    _run(["python", str(download_script)], cwd=maa2_root)
