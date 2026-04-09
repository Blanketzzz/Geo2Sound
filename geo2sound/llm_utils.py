from __future__ import annotations

import os
import re
from pathlib import Path
from typing import List

from .prompts import (
    CAPTION_SYSTEM,
    CAPTION_USER,
    OURS_HYPOTHESIS_SYSTEM,
    OURS_HYPOTHESIS_USER_TEMPLATE,
)


def _load_dotenv_if_present() -> None:
    env_path = Path(__file__).resolve().parent.parent / ".env"
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("#") or "=" not in s:
            continue
        k, v = s.split("=", 1)
        k = k.strip()
        v = v.strip().strip("\"'")
        if k and k not in os.environ:
            os.environ[k] = v


def _normalize_single_sentence(text: str) -> str:
    cleaned = (text or "").strip().replace("\n", " ")
    cleaned = re.sub(r"\s+", " ", cleaned)
    cleaned = cleaned.strip(" \"'")
    return cleaned


def _parse_two_sentences(raw: str) -> List[str]:
    txt = (raw or "").strip()
    lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
    out: List[str] = []

    for ln in lines:
        m = re.match(r"^\s*(?:\d+[\.\)]\s*)?(.*)$", ln)
        if not m:
            continue
        s = _normalize_single_sentence(m.group(1))
        if s:
            out.append(s)

    # Fallback: split by sentence punctuation if formatted output fails.
    if len(out) < 2:
        parts = re.split(r"(?<=[\.\!\?])\s+", txt)
        out = [_normalize_single_sentence(p) for p in parts if _normalize_single_sentence(p)]

    # Deduplicate while keeping order.
    dedup: List[str] = []
    for s in out:
        if s not in dedup:
            dedup.append(s)
    return dedup[:2]


def _build_llm(model: str, base_url: str):
    from openai import OpenAI

    _load_dotenv_if_present()
    api_key = (
        os.environ.get("LINKAPI_API_KEY")
        or os.environ.get("OPENAI_API_KEY")
        or os.environ.get("GEMINI_API_KEY")
    )
    if not api_key:
        raise RuntimeError("Missing LINKAPI_API_KEY / OPENAI_API_KEY / GEMINI_API_KEY.")

    resolved_base_url = (
        os.environ.get("LINKAPI_BASE_URL")
        or os.environ.get("OPENAI_BASE_URL")
        or base_url
    )
    client = OpenAI(api_key=api_key, base_url=resolved_base_url.rstrip("/"))

    class _Client:
        def __init__(self, c: OpenAI, m: str):
            self.c = c
            self.m = m

        def chat(self, system: str, user: str, media=None) -> str:
            media = media or {}
            content = [{"type": "text", "text": f"[SYSTEM]\n{system}\n\n[USER]\n{user}"}]
            for img in media.get("images", []) or []:
                p = Path(img)
                import base64
                import mimetypes

                mt, _ = mimetypes.guess_type(str(p))
                mime = mt or "image/png"
                b64 = base64.b64encode(p.read_bytes()).decode("ascii")
                content.append(
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:{mime};base64,{b64}"},
                    }
                )

            resp = self.c.chat.completions.create(
                model=self.m,
                messages=[{"role": "user", "content": content}],
            )
            choice = resp.choices[0] if resp.choices else None
            if choice and getattr(choice, "message", None):
                return (choice.message.content or "").strip()
            return ""

    return _Client(client, model)


def generate_base_caption(image_path: Path, model: str, base_url: str) -> str:
    llm = _build_llm(model=model, base_url=base_url)
    raw = llm.chat(CAPTION_SYSTEM, CAPTION_USER, media={"images": [str(image_path)]})
    c0 = _normalize_single_sentence(raw)
    if not c0:
        raise RuntimeError("LLM failed to produce base caption.")
    return c0


def generate_semantic_hypotheses(c0: str, model: str, base_url: str) -> List[str]:
    llm = _build_llm(model=model, base_url=base_url)
    user = OURS_HYPOTHESIS_USER_TEMPLATE.format(c0=c0)
    raw = llm.chat(OURS_HYPOTHESIS_SYSTEM, user)
    two = _parse_two_sentences(raw)

    # Guaranteed 3 hypotheses: [C0, C1, C2]
    if len(two) == 0:
        two = [c0, c0]
    elif len(two) == 1:
        two = [two[0], c0]
    return [c0, two[0], two[1]]
