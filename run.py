#!/usr/bin/env python3
"""CLI entry point for the speech data pipeline.

Examples
--------
# Offline smoke test with the mock diarizer on a local file:
python run.py --input urls.example.txt --backend mock

# Real diarization (needs HUGGINGFACE_TOKEN in the environment):
python run.py --input urls.txt --backend pyannote --out outputs
"""
from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path

from src.pipeline import run_batch
from src.utils import setup_logging


def _load_dotenv() -> None:
    """Load a local .env if python-dotenv is installed. Optional, dev-only.

    Secrets live in the environment (or an untracked .env), never in code.
    """
    try:
        from dotenv import load_dotenv  # noqa: WPS433
        load_dotenv()
    except ImportError:
        pass


def read_sources(input_path: Path) -> list[str]:
    """Read one URL or file path per line, ignoring blanks and # comments."""
    sources = []
    for line in input_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            sources.append(line)
    return sources


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Speech data pipeline: acquire -> diarize -> annotate.")
    p.add_argument("--input", required=True, type=Path,
                   help="Text file with one URL or local media path per line.")
    p.add_argument("--out", type=Path, default=Path("outputs"), help="Output directory.")
    p.add_argument("--work", type=Path, default=Path("work"), help="Scratch directory for downloads/WAVs.")
    p.add_argument("--backend", choices=["pyannote", "mock"], default="mock",
                   help="Diarization backend. 'mock' needs no model/token.")
    p.add_argument("--emotion", choices=["none", "hf", "mock"], default="none",
                   help="Emotion/style tagging backend. 'hf' uses a public model "
                        "(no token); 'mock' needs nothing; 'none' disables it.")
    p.add_argument("--retries", type=int, default=3, help="Download retry attempts.")
    p.add_argument("--force", action="store_true", help="Reprocess items even if already in the manifest.")
    p.add_argument("--verbose", action="store_true", help="Debug-level logging.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    _load_dotenv()
    logger = setup_logging(args.out / "logs", level=logging.DEBUG if args.verbose else logging.INFO)

    try:
        sources = read_sources(args.input)
    except FileNotFoundError:
        raise SystemExit(f"Input file not found: {args.input}")
    if not sources:
        raise SystemExit(f"No sources found in {args.input}")

    hf_token = os.environ.get("HUGGINGFACE_TOKEN")
    try:
        run_batch(
            sources=sources,
            out_dir=args.out,
            work_dir=args.work,
            backend=args.backend,
            hf_token=hf_token,
            emotion_backend=args.emotion,
            retries=args.retries,
            force=args.force,
        )
    except (ValueError, RuntimeError) as exc:
        # Configuration/setup errors: report cleanly, no stack trace to the user.
        logger.error("%s", exc)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
