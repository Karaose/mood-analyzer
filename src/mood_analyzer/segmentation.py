from __future__ import annotations

from dataclasses import dataclass

import librosa
import numpy as np

@dataclass(frozen=True)
class MusicSection:
    index: int
    start: float
    end: float


def _auto_section_count(duration: float, min_section_sec: float) -> int:
    if duration <= max(12.0, min_section_sec * 1.5):
        return 1

    # Aim for roughly one musical section every ~24s, bounded by duration/min_section_sec.
    target = int(round(duration / 24.0))
    max_allowed = max(2, int(duration // max(4.0, min_section_sec)))
    return max(2, min(14, max_allowed, target))


def _merge_short_sections(
    boundaries: list[float],
    min_section_sec: float,
) -> list[float]:
    if len(boundaries) <= 2:
        return boundaries

    cleaned = [boundaries[0]]
    for point in boundaries[1:-1]:
        if point - cleaned[-1] >= min_section_sec:
            cleaned.append(point)
    cleaned.append(boundaries[-1])

    # If the trailing section is too short, merge it into the previous section.
    if len(cleaned) > 2 and (cleaned[-1] - cleaned[-2]) < min_section_sec:
        cleaned.pop(-2)

    return cleaned


def segment_music_sections(
    y: np.ndarray,
    sr: int,
    *,
    num_sections: int | None = None,
    min_section_sec: float = 8.0,
) -> list[MusicSection]:
    """
    Stage 1 (librosa): Split a song into musically coherent structural sections
    using beat-synchronous chroma + MFCC + spectral contrast + agglomerative clustering.
    """
    duration = float(len(y)) / float(sr) if sr > 0 else 0.0
    if duration <= 0.0:
        return []

    target_k = (
        max(1, int(num_sections))
        if num_sections is not None and num_sections > 0
        else _auto_section_count(duration, min_section_sec)
    )

    if target_k <= 1 or duration <= max(6.0, min_section_sec):
        return [MusicSection(index=0, start=0.0, end=round(duration, 3))]

    hop_length = 512

    # Beat tracking on onset strength so section splits snap cleanly to musical beats.
    onset_env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop_length)
    _, beat_frames = librosa.beat.beat_track(
        onset_envelope=onset_env,
        sr=sr,
        hop_length=hop_length,
        trim=False,
    )

    total_frames = int(np.ceil(len(y) / hop_length))
    if len(beat_frames) < target_k + 2:
        # Fallback to uniform frame grid if beat tracking yields too few beats.
        step = max(1, total_frames // max(target_k * 4, 8))
        beat_frames = np.arange(0, total_frames, step, dtype=int)

    beat_frames = librosa.util.fix_frames(
        beat_frames,
        x_min=0,
        x_max=max(1, total_frames - 1),
    )

    # Extract complementary harmonic, timbral, and energy features.
    y_harm, _ = librosa.effects.hpss(y)
    chroma = librosa.feature.chroma_cqt(
        y=y_harm,
        sr=sr,
        hop_length=hop_length,
    )
    mfcc = librosa.feature.mfcc(
        y=y,
        sr=sr,
        n_mfcc=13,
        hop_length=hop_length,
    )
    contrast = librosa.feature.spectral_contrast(
        y=y,
        sr=sr,
        hop_length=hop_length,
    )
    rms = librosa.feature.rms(y=y, hop_length=hop_length)

    # Synchronize features to beat intervals.
    chroma_sync = librosa.util.sync(chroma, beat_frames, aggregate=np.median)
    mfcc_sync = librosa.util.sync(mfcc, beat_frames, aggregate=np.mean)
    contrast_sync = librosa.util.sync(contrast, beat_frames, aggregate=np.mean)
    rms_sync = librosa.util.sync(rms, beat_frames, aggregate=np.mean)

    # Stack normalized features (with higher weight on energy & timbre for mood shifts).
    def _zscore(mat: np.ndarray) -> np.ndarray:
        mean = np.mean(mat, axis=1, keepdims=True)
        std = np.std(mat, axis=1, keepdims=True) + 1e-6
        return (mat - mean) / std

    features = np.vstack(
        [
            _zscore(chroma_sync) * 0.9,
            _zscore(mfcc_sync) * 1.1,
            _zscore(contrast_sync) * 0.8,
            _zscore(rms_sync) * 1.6,
        ]
    )

    n_beats = features.shape[1]
    k = max(1, min(target_k, n_beats))

    if k <= 1:
        return [MusicSection(index=0, start=0.0, end=round(duration, 3))]

    # Smooth self-similarity via recurrence filtering, then agglomerative segmentation.
    if n_beats >= 6:
        rec = librosa.segment.recurrence_matrix(
            features,
            mode="affinity",
            sym=True,
            k=min(max(3, n_beats // 10), n_beats - 1),
        )
        smoothed = features @ (rec / (np.sum(rec, axis=1, keepdims=True) + 1e-6))
        combined = np.vstack([features, smoothed * 0.5])
    else:
        combined = features

    bound_beats = librosa.segment.agglomerative(combined, k)
    bound_beats = np.sort(np.unique(bound_beats))

    # Convert beat indices to timestamps.
    beat_times = librosa.frames_to_time(beat_frames, sr=sr, hop_length=hop_length)
    raw_times: list[float] = [0.0]
    for b_idx in bound_beats:
        if 0 < b_idx < len(beat_times):
            t = float(beat_times[b_idx])
            if 0.0 < t < duration:
                raw_times.append(t)
    raw_times.append(duration)

    merged = _merge_short_sections(raw_times, min_section_sec=max(1.0, min_section_sec))

    sections: list[MusicSection] = []
    for idx in range(len(merged) - 1):
        start = round(float(merged[idx]), 3)
        end = round(float(merged[idx + 1]), 3)
        if end - start >= 0.2:
            sections.append(MusicSection(index=len(sections), start=start, end=end))

    if not sections:
        return [MusicSection(index=0, start=0.0, end=round(duration, 3))]

    return sections
