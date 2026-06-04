"""End-to-end tests that run fully offline using the mock diarizer.

A short WAV is synthesised with the standard library, so these tests need no
network, no model download, and no third-party audio packages.
"""
from __future__ import annotations

import json
import math
import struct
import wave
from pathlib import Path

import pytest

from src.diarize import MockDiarizer, Segment
from src.emotion import MockEmotionTagger, EmotionTag
from src.outputs import build_record, write_rttm, write_json, append_csv_summary
from src.pipeline import run_batch, Manifest, process_one
from src.utils import stable_id


def make_wav(path: Path, seconds: float = 12.0, rate: int = 16_000) -> Path:
    """Write a short mono 16-bit sine-wave WAV using only the stdlib."""
    path.parent.mkdir(parents=True, exist_ok=True)
    n = int(seconds * rate)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)        # 16-bit
        wf.setframerate(rate)
        frames = bytearray()
        for i in range(n):
            sample = int(3000 * math.sin(2 * math.pi * 220 * (i / rate)))
            frames += struct.pack("<h", sample)
        wf.writeframes(bytes(frames))
    return path


def test_mock_diarizer_covers_duration(tmp_path):
    wav = make_wav(tmp_path / "a.wav", seconds=12.0)
    segments = MockDiarizer(segment_seconds=5.0, num_speakers=2).diarize(wav)
    assert len(segments) == 3                      # 5 + 5 + 2
    assert segments[0].speaker != segments[1].speaker
    assert math.isclose(segments[-1].end, 12.0, abs_tol=0.05)


def test_output_writers(tmp_path):
    segs = [Segment(0.0, 5.0, "SPEAKER_00"), Segment(5.0, 9.0, "SPEAKER_01")]
    rec = build_record("abc123", "local.wav", "Local", 9.0, segs, "mock")

    rttm = tmp_path / "abc123.rttm"
    write_rttm("abc123", segs, rttm)
    lines = rttm.read_text().strip().splitlines()
    assert len(lines) == 2
    parts = lines[0].split()
    assert parts[0] == "SPEAKER" and parts[1] == "abc123"
    assert parts[3] == "0.000" and parts[4] == "5.000"   # start, duration

    js = tmp_path / "abc123.json"
    write_json(rec, js)
    data = json.loads(js.read_text())
    assert data["num_speakers"] == 2
    assert len(data["segments"]) == 2

    csv_path = tmp_path / "summary.csv"
    append_csv_summary(rec, csv_path)
    append_csv_summary(rec, csv_path)               # second row, same header
    rows = csv_path.read_text().strip().splitlines()
    assert rows[0].startswith("audio_id")
    assert len(rows) == 3                            # header + 2 rows


def test_pipeline_end_to_end_and_idempotency(tmp_path):
    wav = make_wav(tmp_path / "clip.wav", seconds=10.0)
    out = tmp_path / "out"
    work = tmp_path / "work"

    results = run_batch([str(wav)], out_dir=out, work_dir=work, backend="mock")
    assert results[0].status == "done"
    aid = stable_id(str(wav))
    assert (out / "json" / f"{aid}.json").exists()
    assert (out / "rttm" / f"{aid}.rttm").exists()
    assert (out / "summary.csv").exists()

    # Re-running must skip the already-processed item (idempotency).
    results2 = run_batch([str(wav)], out_dir=out, work_dir=work, backend="mock")
    assert results2[0].status == "skipped"


def test_failure_is_isolated(tmp_path):
    """A bad input is marked failed; the batch keeps going for good inputs."""
    good = make_wav(tmp_path / "good.wav", seconds=8.0)
    bad = "https://this-host-does-not-exist.invalid/video"   # will fail acquisition
    out = tmp_path / "out"
    work = tmp_path / "work"

    results = run_batch([bad, str(good)], out_dir=out, work_dir=work, backend="mock", retries=1)
    by_source = {r.source: r.status for r in results}
    assert by_source[bad] == "failed"
    assert by_source[str(good)] == "done"


def test_emotion_mock_tagging_and_json(tmp_path):
    segs = [Segment(0.0, 5.0, "SPEAKER_00"), Segment(5.0, 9.0, "SPEAKER_01")]
    tags = MockEmotionTagger().tag(tmp_path / "x.wav", segs)   # mock ignores the path
    assert len(tags) == len(segs)
    assert all(0.0 <= t.score <= 1.0 for t in tags)

    rec = build_record("emo1", "local.wav", "L", 9.0, segs, "mock",
                       tags=tags, emotion_model="mock")
    js = tmp_path / "emo1.json"
    write_json(rec, js)
    data = json.loads(js.read_text())
    assert data["emotion_model"] == "mock"
    assert "emotion" in data["segments"][0]
    assert "emotion_score" in data["segments"][0]

    csv_path = tmp_path / "summary.csv"
    append_csv_summary(rec, csv_path)
    header, row = csv_path.read_text().strip().splitlines()
    assert "dominant_emotion" in header and "emotion_model" in header
    assert "mock" in row


def test_pipeline_with_emotion_end_to_end(tmp_path):
    wav = make_wav(tmp_path / "clip.wav", seconds=10.0)
    out, work = tmp_path / "out", tmp_path / "work"
    results = run_batch([str(wav)], out_dir=out, work_dir=work,
                        backend="mock", emotion_backend="mock")
    assert results[0].status == "done"
    aid = stable_id(str(wav))
    data = json.loads((out / "json" / f"{aid}.json").read_text())
    assert data["emotion_model"] == "mock"
    assert all("emotion" in s for s in data["segments"])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
