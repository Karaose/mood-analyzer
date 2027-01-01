from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import soundfile as sf

from .audio_io import decode_to_mono_wav
from .segmentation import segment_music_sections
from .strategies.base import SectionMoodResult
from .strategies.registry import STRATEGY_NAMES, get_strategy

SAMPLE_RATE = 22050

def _ensure_utf8_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            reconfigure(encoding="utf-8", errors="replace")

def _merge_consecutive_moods(
    sections: list[SectionMoodResult],
) -> list[SectionMoodResult]:
    if len(sections) <= 1:
        return sections

    merged: list[SectionMoodResult] = [sections[0]]
    for current in sections[1:]:
        prev = merged[-1]
        if current.mood == prev.mood:
            prev_dur = max(0.01, prev.end - prev.start)
            cur_dur = max(0.01, current.end - current.start)
            total_dur = prev_dur + cur_dur
            merged[-1] = SectionMoodResult(
                index=prev.index,
                start=prev.start,
                end=current.end,
                mood=prev.mood,
                confidence=round(
                    (prev.confidence * prev_dur + current.confidence * cur_dur)
                    / total_dur,
                    3,
                ),
                bpm=round(
                    (prev.bpm * prev_dur + current.bpm * cur_dur) / total_dur,
                    1,
                ),
                energy=round(
                    (prev.energy * prev_dur + current.energy * cur_dur) / total_dur,
                    3,
                ),
                mode=prev.mode if prev_dur >= cur_dur else current.mode,
                scores=prev.scores,
            )
        else:
            merged.append(
                SectionMoodResult(
                    index=len(merged),
                    start=current.start,
                    end=current.end,
                    mood=current.mood,
                    confidence=current.confidence,
                    bpm=current.bpm,
                    energy=current.energy,
                    mode=current.mode,
                    scores=current.scores,
                )
            )
    return merged

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="karaose-mood",
        description="Segment music sections with librosa and classify mood per section with Essentia.",
    )
    parser.add_argument(
        "input",
        type=Path,
        help="Path to song audio file.",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        required=True,
        help="Output JSON path for mood analysis result.",
    )
    parser.add_argument(
        "--engine",
        choices=list(STRATEGY_NAMES),
        default="librosa",
        help="Mood classification engine (default: librosa).",
    )
    parser.add_argument(
        "--sections",
        type=int,
        default=0,
        help="Optional target section count (0 = automatic).",
    )
    parser.add_argument(
        "--min-section-sec",
        type=float,
        default=8.0,
        help="Minimum section duration in seconds (default: 8.0).",
    )
    parser.add_argument(
        "--merge-same-mood",
        action="store_true",
        help="Merge consecutive sections that have the same predicted mood.",
    )
    parser.add_argument(
        "--prefix",
        default="MOOD:",
        help="Prefix for generated WebSocket message text (default: MOOD:).",
    )
    parser.add_argument(
        "--essentia-models",
        type=Path,
        default=None,
        help="Optional folder containing Essentia Discogs-EffNet + mood_*.pb models.",
    )
    parser.add_argument(
        "--ffmpeg",
        default=None,
        help="Explicit path to ffmpeg executable (auto-detected if omitted).",
    )
    return parser

def main(argv: list[str] | None = None) -> int:
    # Ensure UTF-8 stdout/stderr for Windows console (yes it is that annoying)
    _ensure_utf8_stdio()
    
    parser = build_parser()
    args = parser.parse_args(argv)

    input_path: Path = args.input.resolve()
    if not input_path.is_file():
        parser.error(f"Input audio file not found: {input_path}")

    strategy = get_strategy(args.engine)
    strategy.validate_args(args, parser)

    with tempfile.TemporaryDirectory(prefix="karaose_mood_") as tmp:
        work_dir = Path(tmp)
        print(f"[1/3] Decoding {input_path.name} to {SAMPLE_RATE}Hz mono WAV...")
        mono_wav = decode_to_mono_wav(
            input_path,
            work_dir / "song_mono.wav",
            sample_rate=SAMPLE_RATE,
            ffmpeg_path=args.ffmpeg,
        )
        y, sr = sf.read(str(mono_wav), dtype="float32")

    duration = float(len(y)) / float(sr) if sr > 0 else 0.0

    print("[2/3] Segmenting music sections with librosa...")
    sections = segment_music_sections(
        y,
        sr,
        num_sections=args.sections if args.sections > 0 else None,
        min_section_sec=max(2.0, float(args.min_section_sec)),
    )

    print(
        f"[3/3] Classifying mood for {len(sections)} section(s) with engine '{strategy.name}'..."
    )
    backend, essentia_available, results = strategy.classify(
        y,
        sr,
        sections,
        args=args,
    )

    if args.merge_same_mood:
        results = _merge_consecutive_moods(results)

    prefix = str(args.prefix)
    payload = {
        "backend": backend,
        "essentiaAvailable": essentia_available,
        "duration": round(duration, 3),
        "sections": [
            {
                "index": item.index,
                "s": item.start,
                "e": item.end,
                "mood": item.mood,
                "confidence": item.confidence,
                "message": f"{prefix}{item.mood}",
                "bpm": item.bpm,
                "energy": item.energy,
                "mode": item.mode,
                "scores": item.scores,
            }
            for item in results
        ],
    }

    output_path: Path = args.output.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
        f.write("\n")

    print(
        f"Done! Analyzed {len(results)} section(s) using {backend} -> {output_path}"
    )
    return 0
