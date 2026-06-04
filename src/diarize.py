"""Stage 2 - speaker diarization ("who spoke when").

We define a small `Diarizer` interface with two implementations:

* `PyannoteDiarizer` - real inference using pyannote.audio (a gated HuggingFace
  model; needs a token and a one-time license acceptance).
* `MockDiarizer` - deterministic synthetic segments so the pipeline, tests, and
  CI can run with no GPU, no token, and no model download.

Selecting the backend by config keeps the heavy ML dependency optional and makes
the whole pipeline testable - the diarizer is just a component behind an
interface.
"""
from __future__ import annotations

import logging
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

logger = logging.getLogger("pipeline.diarize")


@dataclass(frozen=True)
class Segment:
    """One contiguous stretch of speech attributed to one speaker."""
    start: float       # seconds
    end: float         # seconds
    speaker: str       # e.g. "SPEAKER_00"

    @property
    def duration(self) -> float:
        return round(self.end - self.start, 3)


class Diarizer(Protocol):
    def diarize(self, wav_path: Path) -> list[Segment]:
        ...


def _wav_duration_seconds(wav_path: Path) -> float:
    """Read duration from the WAV header without loading the whole file."""
    with wave.open(str(wav_path), "rb") as wf:
        frames = wf.getnframes()
        rate = wf.getframerate()
        return frames / float(rate) if rate else 0.0


class MockDiarizer:
    """Produces deterministic two-speaker segments by slicing the audio.

    Not a real model - it exists so the pipeline is runnable and testable
    offline. The output shape is identical to the real diarizer, so swapping
    backends changes nothing downstream.
    """

    def __init__(self, segment_seconds: float = 5.0, num_speakers: int = 2):
        self.segment_seconds = segment_seconds
        self.num_speakers = max(1, num_speakers)

    def diarize(self, wav_path: Path) -> list[Segment]:
        total = _wav_duration_seconds(wav_path)
        segments: list[Segment] = []
        start = 0.0
        idx = 0
        while start < total:
            end = min(start + self.segment_seconds, total)
            speaker = f"SPEAKER_{idx % self.num_speakers:02d}"
            segments.append(Segment(round(start, 3), round(end, 3), speaker))
            start = end
            idx += 1
        logger.info("MockDiarizer produced %d segments over %.1fs", len(segments), total)
        return segments


class PyannoteDiarizer:
    """Real diarization via pyannote.audio's pretrained pipeline.

    Requires:
      * `pip install pyannote.audio`
      * a HuggingFace token in the HUGGINGFACE_TOKEN env var
      * accepting the model terms at huggingface.co/pyannote/speaker-diarization-3.1
    The model is loaded lazily and cached on first use.
    """

    def __init__(self, model_name: str = "pyannote/speaker-diarization-3.1", hf_token: str | None = None):
        self.model_name = model_name
        self.hf_token = hf_token
        self._pipeline = None

    def _load(self):
        if self._pipeline is not None:
            return
        try:
            import torch  # noqa: WPS433
            from pyannote.audio import Pipeline  # noqa: WPS433
        except ImportError as exc:
            raise RuntimeError(
                "pyannote.audio/torch not installed. Run `pip install pyannote.audio` "
                "or use the mock backend (--mock)."
            ) from exc

        if not self.hf_token:
            raise RuntimeError(
                "No HuggingFace token. Set HUGGINGFACE_TOKEN and accept the model "
                "terms at huggingface.co/pyannote/speaker-diarization-3.1."
            )

        logger.info("Loading diarization model '%s' (first run downloads weights)...", self.model_name)
        # Newer pyannote/huggingface_hub renamed `use_auth_token` -> `token`.
        # Try the new name first, fall back to the old one for older installs.
        try:
            self._pipeline = Pipeline.from_pretrained(self.model_name, token=self.hf_token)
        except TypeError:
            self._pipeline = Pipeline.from_pretrained(self.model_name, use_auth_token=self.hf_token)
        if torch.cuda.is_available():
            self._pipeline.to(torch.device("cuda"))
            logger.info("Running diarization on GPU")

    def diarize(self, wav_path: Path) -> list[Segment]:
        self._load()
        import torch  # noqa: WPS433
        import soundfile as sf  # noqa: WPS433

        # Feed audio in-memory (channel, time) instead of a file path. This is
        # pyannote's recommended path and avoids the torchcodec/FFmpeg-DLL decoder,
        # which is brittle on some platforms. We already produced a clean 16 kHz
        # mono WAV in the acquisition stage, so reading it with soundfile is safe.
        audio, sr = sf.read(str(wav_path), dtype="float32")
        if audio.ndim == 1:
            waveform = torch.from_numpy(audio).unsqueeze(0)          # (1, time)
        else:
            waveform = torch.from_numpy(audio.T).contiguous()        # (channel, time)

        annotation = self._pipeline({"waveform": waveform, "sample_rate": sr})
        segments = [
            Segment(round(turn.start, 3), round(turn.end, 3), str(speaker))
            for turn, _, speaker in annotation.itertracks(yield_label=True)
        ]
        logger.info("pyannote produced %d segments", len(segments))
        return segments


def build_diarizer(backend: str, hf_token: str | None = None) -> Diarizer:
    """Factory: return a diarizer for the requested backend."""
    backend = backend.lower()
    if backend == "mock":
        return MockDiarizer()
    if backend == "pyannote":
        return PyannoteDiarizer(hf_token=hf_token)
    raise ValueError(f"Unknown diarization backend: {backend!r} (use 'pyannote' or 'mock')")
