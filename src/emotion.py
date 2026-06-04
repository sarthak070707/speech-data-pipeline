"""Stage 2b - emotion & style tagging.

After diarization tells us *who* spoke *when*, this stage classifies *how* each
segment was spoken - the emotion / speaking style. That label is exactly the kind
of annotation expressive-TTS training needs.

Same design as the diarizer: a small `EmotionTagger` interface with two backends:

* `HFEmotionTagger` - real inference with a HuggingFace audio-classification model
  (default `superb/wav2vec2-base-superb-er`, which is public - no token needed).
* `MockEmotionTagger` - deterministic labels, no model/audio libs, for tests + CI.

The tagger consumes the diarization `Segment`s and returns one `EmotionTag` per
segment, aligned by index. The diarizer interface is untouched.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from .diarize import Segment

logger = logging.getLogger("pipeline.emotion")

# Label set of the default SUPERB emotion-recognition model.
_MOCK_LABELS = ["neutral", "happy", "sad", "angry"]


@dataclass(frozen=True)
class EmotionTag:
    label: str
    score: float       # model confidence in [0, 1]


class EmotionTagger(Protocol):
    def tag(self, wav_path: Path, segments: list[Segment]) -> list[EmotionTag]:
        ...


class MockEmotionTagger:
    """Deterministic per-segment labels. Reads no audio, needs no model."""

    def __init__(self, labels: list[str] | None = None):
        self.labels = labels or _MOCK_LABELS

    def tag(self, wav_path: Path, segments: list[Segment]) -> list[EmotionTag]:
        tags: list[EmotionTag] = []
        for i, _seg in enumerate(segments):
            label = self.labels[i % len(self.labels)]
            score = round(0.70 + 0.05 * (i % 5), 3)   # stable, varied, in range
            tags.append(EmotionTag(label, score))
        logger.info("MockEmotionTagger tagged %d segments", len(tags))
        return tags


class HFEmotionTagger:
    """Real emotion classification via a HuggingFace audio-classification pipeline.

    For each diarization segment we slice that span of audio and run the
    classifier, keeping the top-scoring label. The model and audio libraries are
    imported lazily so the rest of the pipeline runs without them.
    """

    def __init__(self, model_name: str = "superb/wav2vec2-base-superb-er"):
        self.model_name = model_name
        self._clf = None

    def _load(self):
        if self._clf is not None:
            return
        try:
            from transformers import pipeline  # noqa: WPS433
        except ImportError as exc:
            raise RuntimeError(
                "transformers not installed. Run `pip install transformers soundfile` "
                "or use the mock backend (--emotion mock)."
            ) from exc
        logger.info("Loading emotion model '%s' (first run downloads weights)...", self.model_name)
        self._clf = pipeline("audio-classification", model=self.model_name)

    def tag(self, wav_path: Path, segments: list[Segment]) -> list[EmotionTag]:
        self._load()
        try:
            import soundfile as sf  # noqa: WPS433
        except ImportError as exc:
            raise RuntimeError("soundfile not installed. Run `pip install soundfile`.") from exc

        audio, sr = sf.read(str(wav_path))
        tags: list[EmotionTag] = []
        for seg in segments:
            start = max(0, int(seg.start * sr))
            stop = min(len(audio), int(seg.end * sr))
            chunk = audio[start:stop]
            if len(chunk) == 0:
                tags.append(EmotionTag("unknown", 0.0))
                continue
            preds = self._clf({"array": chunk, "sampling_rate": sr})
            top = max(preds, key=lambda p: p["score"])
            tags.append(EmotionTag(str(top["label"]), round(float(top["score"]), 4)))
        logger.info("HFEmotionTagger tagged %d segments", len(tags))
        return tags


def build_emotion_tagger(backend: str) -> EmotionTagger | None:
    """Factory. Returns None for the 'none' backend (tagging disabled)."""
    backend = backend.lower()
    if backend == "none":
        return None
    if backend == "mock":
        return MockEmotionTagger()
    if backend == "hf":
        return HFEmotionTagger()
    raise ValueError(f"Unknown emotion backend: {backend!r} (use 'none', 'hf', or 'mock')")
