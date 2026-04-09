#!/usr/bin/env python3
"""
Download Make-An-Audio 2 pretrained weights.
- maa2.ckpt: Huggingface ByteDance/Make-An-Audio-2 (~7.3GB)
- BigVGAN: Google Drive (vocoder)
- CLAP: Huggingface microsoft/msclap (text encoder)
"""
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

CKPT_DIR = Path(__file__).resolve().parent / "useful_ckpts"
PROGRESS_LOG = Path(__file__).resolve().parent / "download_progress.log"


def _log(msg: str):
    """同时打印并追加到 progress 日志"""
    print(msg, flush=True)
    with open(PROGRESS_LOG, "a", encoding="utf-8") as f:
        f.write(msg + "\n")
        f.flush()


def _poll_progress(total_mb: float, desc: str, stop_event: threading.Event, target_path: Path = None):
    """后台线程：每 2 秒检查，进度变化或每 10 秒保活输出"""
    last_sz = -1
    last_log_time = 0
    cache_root = Path.home() / ".cache/huggingface/hub"
    _log(f"[{desc}] 开始下载，等待首字节...")
    while not stop_event.is_set():
        sz = 0
        # 1) 目标文件（下载完成后会出现在这）
        if target_path and target_path.exists():
            sz = target_path.stat().st_size
        # 2) HF cache：ByteDance 目录
        if sz == 0 and cache_root.exists():
            for d in cache_root.glob("models--ByteDance*"):
                for f in d.rglob("*"):
                    if f.is_file():
                        sz += f.stat().st_size
                break
        # 3) local_dir：useful_ckpts 下任意 .incomplete
        if sz == 0 and target_path:
            for p in target_path.parent.rglob("*.incomplete"):
                if p.is_file():
                    sz += p.stat().st_size
                    break
        now = time.monotonic()
        if sz > 0:
            mb = sz / (1024 * 1024)
            pct = min(99.9, 100.0 * mb / total_mb) if total_mb else 0
            # 大小变化则立即输出；否则每 10 秒保活
            if sz != last_sz:
                _log(f"[{desc}] {mb:.1f} MB / ~{total_mb:.0f} MB ({pct:.1f}%)")
                last_sz = sz
                last_log_time = now
            elif now - last_log_time >= 10:
                _log(f"[{desc}] {mb:.1f} MB / ~{total_mb:.0f} MB ({pct:.1f}%) [still downloading...]")
                last_log_time = now
        elif now - last_log_time >= 10:
            _log(f"[{desc}] 等待首字节...")
            last_log_time = now
        time.sleep(2)


def main():
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    (CKPT_DIR / "CLAP").mkdir(parents=True, exist_ok=True)
    (CKPT_DIR / "bigvgan").mkdir(parents=True, exist_ok=True)

    # 1. maa2.ckpt from Huggingface
    maa2_path = CKPT_DIR / "maa2.ckpt"
    if not maa2_path.exists():
        _log("\n>>> Download maa2.ckpt (~7.3GB) from Huggingface")
        _log("Starting... (progress will update every 3s)")
        stop_ev = threading.Event()
        t = threading.Thread(
            target=_poll_progress,
            args=(7300, "maa2.ckpt", stop_ev, maa2_path),
            daemon=True,
        )
        t.start()
        try:
            from huggingface_hub import hf_hub_download
            hf_hub_download(
                repo_id="ByteDance/Make-An-Audio-2",
                filename="maa2.ckpt",
                local_dir=str(CKPT_DIR),
            )
        finally:
            stop_ev.set()
    else:
        print("maa2.ckpt exists, skip.")

    # 2. CLAP weights from Huggingface
    clap_pth = CKPT_DIR / "CLAP" / "CLAP_weights_2022.pth"
    if not clap_pth.exists():
        print("\n>>> Download CLAP_weights_2022.pth from Huggingface")
        from huggingface_hub import hf_hub_download
        hf_hub_download(
            repo_id="microsoft/msclap",
            filename="CLAP_weights_2022.pth",
            local_dir=str(CKPT_DIR / "CLAP"),
        )
    else:
        print("CLAP_weights_2022.pth exists, skip.")

    # 3. BigVGAN from Google Drive (need gdown)
    bigvgan_pt = CKPT_DIR / "bigvgan" / "best_netG.pt"
    bigvgan_yml = CKPT_DIR / "bigvgan" / "args.yml"
    if not bigvgan_pt.exists() or not bigvgan_yml.exists():
        try:
            import gdown
        except ImportError:
            subprocess.run([sys.executable, "-m", "pip", "install", "gdown"], check=True)
            import gdown
        print("\n>>> Download BigVGAN from Google Drive")
        # Folder: https://drive.google.com/drive/folders/13Q9yoxrE83EahAb_7BaeawwjYE4QVGF8
        gdown.download_folder(
            "https://drive.google.com/drive/folders/13Q9yoxrE83EahAb_7BaeawwjYE4QVGF8",
            output=str(CKPT_DIR / "bigvgan"),
            quiet=False,
        )
        if not bigvgan_pt.exists():
            print("BigVGAN download may have failed. Check useful_ckpts/bigvgan/", file=sys.stderr)
            sys.exit(1)
    else:
        print("BigVGAN exists, skip.")

    print("\nDone. useful_ckpts/ structure:")
    for p in sorted(CKPT_DIR.rglob("*")):
        if p.is_file():
            sz = p.stat().st_size / (1024 * 1024)
            print(f"  {p.relative_to(CKPT_DIR)} ({sz:.1f} MB)")


if __name__ == "__main__":
    main()
