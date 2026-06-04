"""Stage 1 - acquisition.

Download media with yt-dlp, then normalise the audio with FFmpeg into the format
diarization models expect: 16 kHz, mono, 16-bit PCM WAV. Both steps are wrapped
in retry/failsafe logic because real-world inputs fail in boring ways (dead
links, geo-blocks, weird containers, transient network errors).
"""
from __future__ import annotations

import logging
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger("pipeline.acquire")

# Diarization models are trained on 16 kHz mono audio. Feeding them 44.1 kHz
# stereo "works" but wastes compute and can hurt accuracy, so we standardise.
TARGET_SAMPLE_RATE = 16_000
TARGET_CHANNELS = 1  # mono


@dataclass
class AcquireResult:
    ok: bool
    wav_path: Path | None
    title: str | None
    error: str | None = None


def _is_local_file(source: str) -> bool:
    return Path(source).exists()


def download_media(url: str, work_dir: Path, retries: int = 3) -> tuple[Path | None, str | None, str | None]:
    """Download a single URL with yt-dlp. Returns (media_path, title, error).

    yt-dlp is imported lazily so the rest of the pipeline (and the test suite)
    can run without it installed.
    """
    try:
        import yt_dlp  # noqa: WPS433  (lazy import is intentional)
    except ImportError:
        return None, None, "yt-dlp is not installed (pip install yt-dlp)"

    work_dir.mkdir(parents=True, exist_ok=True)
    out_tmpl = str(work_dir / "%(id)s.%(ext)s")
    ydl_opts = {
        "outtmpl": out_tmpl,
        "format": "bestaudio/best",
        "quiet": True,
        "no_warnings": True,
        "noplaylist": True,
        "retries": 2,
    }

    last_error = None
    for attempt in range(1, retries + 1):
        try:
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                info = ydl.extract_info(url, download=True)
            media_path = Path(ydl.prepare_filename(info))
            title = info.get("title")
            if not media_path.exists():
                raise FileNotFoundError(f"yt-dlp reported success but {media_path} is missing")
            logger.info("Downloaded '%s' to %s", title, media_path.name)
            return media_path, title, None
        except Exception as exc:  # noqa: BLE001 - we want to retry on anything transient
            last_error = str(exc)
            backoff = 2 ** attempt
            logger.warning("Download attempt %d/%d failed: %s (retrying in %ds)",
                           attempt, retries, last_error, backoff)
            time.sleep(backoff)

    return None, None, f"download failed after {retries} attempts: {last_error}"


def extract_audio(media_path: Path, wav_path: Path) -> str | None:
    """Convert any media file to 16 kHz mono WAV via FFmpeg (subprocess).

    Returns None on success or an error string on failure.
    """
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",                      # overwrite without prompting
        "-i", str(media_path),
        "-ac", str(TARGET_CHANNELS),
        "-ar", str(TARGET_SAMPLE_RATE),
        "-vn",                     # drop any video stream
        "-acodec", "pcm_s16le",    # 16-bit PCM, the standard WAV encoding
        str(wav_path),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    except subprocess.TimeoutExpired:
        return "ffmpeg timed out after 600s"
    except FileNotFoundError:
        return "ffmpeg binary not found on PATH"

    if proc.returncode != 0:
        # FFmpeg writes diagnostics to stderr; keep the tail for the log.
        tail = proc.stderr.strip().splitlines()[-3:]
        return "ffmpeg failed: " + " | ".join(tail)

    if not wav_path.exists() or wav_path.stat().st_size == 0:
        return "ffmpeg produced an empty file"

    logger.info("Extracted audio -> %s (%d kHz, %s)",
                wav_path.name, TARGET_SAMPLE_RATE // 1000,
                "mono" if TARGET_CHANNELS == 1 else "stereo")
    return None


def acquire(source: str, work_dir: Path, audio_id: str, retries: int = 3) -> AcquireResult:
    """Full acquisition for one item: download (if a URL) + extract audio.

    `source` may be a URL or a path to a local media file already on disk.
    """
    wav_path = work_dir / f"{audio_id}.wav"

    if _is_local_file(source):
        media_path = Path(source)
        title = media_path.stem
        logger.info("Using local file %s", media_path.name)
    else:
        media_path, title, error = download_media(source, work_dir, retries=retries)
        if error:
            return AcquireResult(ok=False, wav_path=None, title=None, error=error)

    error = extract_audio(media_path, wav_path)
    if error:
        return AcquireResult(ok=False, wav_path=None, title=title, error=error)

    return AcquireResult(ok=True, wav_path=wav_path, title=title)
