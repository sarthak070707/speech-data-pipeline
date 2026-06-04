"""Stage 3 - structured outputs that downstream model training consumes.

Three formats, each serving a different consumer:
  * RTTM  - the standard diarization interchange format (one line per segment).
  * JSON  - a rich per-file annotation record (segments + metadata).
  * CSV   - a flat one-row-per-file summary for quick inspection / dashboards.
"""
from __future__ import annotations

import csv
import json
import logging
from dataclasses import dataclass
from pathlib import Path

from .diarize import Segment
from .emotion import EmotionTag

logger = logging.getLogger("pipeline.outputs")


@dataclass
class AnnotationRecord:
    audio_id: str
    source: str
    title: str | None
    duration: float
    num_speakers: int
    num_segments: int
    segments: list[Segment]
    diarizer: str
    tags: list[EmotionTag] | None = None       # aligned with segments, if tagged
    emotion_model: str | None = None


def write_rttm(audio_id: str, segments: list[Segment], path: Path) -> None:
    """Write segments in NIST RTTM format.

    Columns: type, file-id, channel, start, duration, ortho, stype, speaker,
    confidence, slat. The two trailing <NA> fields are conventional placeholders.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for seg in segments:
            fh.write(
                f"SPEAKER {audio_id} 1 {seg.start:.3f} {seg.duration:.3f} "
                f"<NA> <NA> {seg.speaker} <NA> <NA>\n"
            )
    logger.info("Wrote RTTM (%d lines) -> %s", len(segments), path.name)


def write_json(record: AnnotationRecord, path: Path) -> None:
    """Write the full annotation record as a JSON object."""
    path.parent.mkdir(parents=True, exist_ok=True)
    seg_dicts = []
    for i, s in enumerate(record.segments):
        entry = {"start": s.start, "end": s.end, "duration": s.duration, "speaker": s.speaker}
        if record.tags is not None and i < len(record.tags):
            entry["emotion"] = record.tags[i].label
            entry["emotion_score"] = record.tags[i].score
        seg_dicts.append(entry)

    payload = {
        "audio_id": record.audio_id,
        "source": record.source,
        "title": record.title,
        "duration_sec": round(record.duration, 3),
        "num_speakers": record.num_speakers,
        "num_segments": record.num_segments,
        "diarizer": record.diarizer,
        "emotion_model": record.emotion_model,
        "segments": seg_dicts,
    }
    with path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    logger.info("Wrote JSON annotation -> %s", path.name)


def append_csv_summary(record: AnnotationRecord, path: Path) -> None:
    """Append (or create) a one-row-per-file CSV summary."""
    path.parent.mkdir(parents=True, exist_ok=True)
    header = ["audio_id", "title", "source", "duration_sec",
              "num_speakers", "num_segments", "diarizer",
              "emotion_model", "dominant_emotion"]

    dominant = ""
    if record.tags:
        counts: dict[str, int] = {}
        for tag in record.tags:
            counts[tag.label] = counts.get(tag.label, 0) + 1
        dominant = max(counts, key=counts.get)

    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        if not exists:
            writer.writerow(header)
        writer.writerow([
            record.audio_id,
            record.title or "",
            record.source,
            f"{record.duration:.3f}",
            record.num_speakers,
            record.num_segments,
            record.diarizer,
            record.emotion_model or "",
            dominant,
        ])
    logger.info("Appended CSV summary row -> %s", path.name)


def build_record(audio_id: str, source: str, title: str | None,
                 duration: float, segments: list[Segment], diarizer: str,
                 tags: list[EmotionTag] | None = None,
                 emotion_model: str | None = None) -> AnnotationRecord:
    speakers = {s.speaker for s in segments}
    return AnnotationRecord(
        audio_id=audio_id,
        source=source,
        title=title,
        duration=duration,
        num_speakers=len(speakers),
        num_segments=len(segments),
        segments=segments,
        diarizer=diarizer,
        tags=tags,
        emotion_model=emotion_model,
    )
