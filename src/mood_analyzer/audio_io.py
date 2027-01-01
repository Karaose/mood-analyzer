from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

COMMON_FFMPEG_PATHS = [
    r"C:\Program Files\ShareX\ffmpeg.exe",
    r"C:\ffmpeg\bin\ffmpeg.exe",
    r"C:\Program Files\ffmpeg\bin\ffmpeg.exe",
]

def find_ffmpeg(explicit: str | None = None) -> str:
    if explicit:
        if os.path.isfile(explicit):
            return explicit
        raise FileNotFoundError(f"Specified ffmpeg not found: {explicit}")

    from_path = shutil.which("ffmpeg")
    if from_path:
        return from_path

    for candidate in COMMON_FFMPEG_PATHS:
        if os.path.isfile(candidate):
            return candidate

    raise FileNotFoundError(
        "ffmpeg not found in PATH or common install locations. "
        "Pass --ffmpeg <path-to-ffmpeg.exe> or install ffmpeg."
    )


def decode_to_mono_wav(
    input_path: Path,
    output_wav: Path,
    sample_rate: int = 22050,
    ffmpeg_path: str | None = None,
) -> Path:
    ffmpeg = find_ffmpeg(ffmpeg_path)
    cmd = [
        ffmpeg,
        "-y",
        "-v",
        "error",
        "-i",
        str(input_path),
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        str(output_wav),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if result.returncode != 0 or not output_wav.is_file():
        raise RuntimeError(
            f"ffmpeg failed to decode {input_path}: {result.stderr.strip()}"
        )
    return output_wav
