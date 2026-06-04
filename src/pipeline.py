"""Orchestration: tie acquire -> diarize -> outputs together, and run safely
over many inputs unattended.

Reliability features:
  * Idempotency  - a manifest records which inputs are done; re-running skips
    them, so a crashed batch can resume without redoing work.
  * Isolation    - one bad input is logged and skipped; it never kills the batch.
  * Logging      - every stage logs what it did, to console and file.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, asdict
from pathlib import Path

from .acquire import acquire
from .diarize import build_diarizer, _wav_duration_seconds
from .emotion import build_emotion_tagger
from .outputs import build_record, write_rttm, write_json, append_csv_summary
from .utils import stable_id

logger = logging.getLogger("pipeline.run")


@dataclass
class ItemResult:
    source: str
    audio_id: str
    status: str           # "done" | "skipped" | "failed"
    error: str | None = None


class Manifest:
    """Tiny JSON-backed record of processed items, keyed by audio_id."""

    def __init__(self, path: Path):
        self.path = path
        self._data: dict[str, dict] = {}
        if path.exists():
            try:
                self._data = json.loads(path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                logger.warning("Manifest %s was corrupt; starting fresh", path.name)
                self._data = {}

    def is_done(self, audio_id: str) -> bool:
        return self._data.get(audio_id, {}).get("status") == "done"

    def mark(self, result: ItemResult) -> None:
        self._data[result.audio_id] = {"source": result.source,
                                        "status": result.status,
                                        "error": result.error}
        self._flush()

    def _flush(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self._data, indent=2), encoding="utf-8")


def process_one(source: str, out_dir: Path, work_dir: Path, diarizer,
                diarizer_name: str, manifest: Manifest, emotion_tagger=None,
                emotion_name: str | None = None, retries: int = 3,
                force: bool = False) -> ItemResult:
    """Run the full pipeline for a single source (URL or local file)."""
    audio_id = stable_id(source)

    if not force and manifest.is_done(audio_id):
        logger.info("Skipping %s (already done)", audio_id)
        return ItemResult(source, audio_id, "skipped")

    try:
        acq = acquire(source, work_dir, audio_id, retries=retries)
        if not acq.ok:
            raise RuntimeError(acq.error)

        segments = diarizer.diarize(acq.wav_path)
        duration = _wav_duration_seconds(acq.wav_path)

        tags = None
        if emotion_tagger is not None:
            tags = emotion_tagger.tag(acq.wav_path, segments)

        record = build_record(audio_id, source, acq.title, duration, segments,
                              diarizer_name, tags=tags, emotion_model=emotion_name)
        write_rttm(audio_id, segments, out_dir / "rttm" / f"{audio_id}.rttm")
        write_json(record, out_dir / "json" / f"{audio_id}.json")
        append_csv_summary(record, out_dir / "summary.csv")

        result = ItemResult(source, audio_id, "done")
    except Exception as exc:  # noqa: BLE001 - isolate per-item failures
        logger.error("Item %s failed: %s", audio_id, exc)
        result = ItemResult(source, audio_id, "failed", error=str(exc))

    manifest.mark(result)
    return result


def run_batch(sources: list[str], out_dir: Path, work_dir: Path, backend: str = "mock",
              hf_token: str | None = None, emotion_backend: str = "none",
              retries: int = 3, force: bool = False) -> list[ItemResult]:
    """Process a list of sources, continuing past individual failures."""
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    diarizer = build_diarizer(backend, hf_token=hf_token)
    emotion_tagger = build_emotion_tagger(emotion_backend)
    emotion_name = None if emotion_tagger is None else emotion_backend
    manifest = Manifest(out_dir / "manifest.json")

    results: list[ItemResult] = []
    for i, source in enumerate(sources, start=1):
        logger.info("[%d/%d] Processing %s", i, len(sources), source)
        results.append(process_one(source, out_dir, work_dir, diarizer, backend,
                                    manifest, emotion_tagger=emotion_tagger,
                                    emotion_name=emotion_name, retries=retries, force=force))

    done = sum(r.status == "done" for r in results)
    skipped = sum(r.status == "skipped" for r in results)
    failed = sum(r.status == "failed" for r in results)
    logger.info("Batch complete: %d done, %d skipped, %d failed", done, skipped, failed)

    (out_dir / "run_report.json").write_text(
        json.dumps([asdict(r) for r in results], indent=2), encoding="utf-8")
    return results
