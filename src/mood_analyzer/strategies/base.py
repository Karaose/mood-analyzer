from __future__ import annotations

import argparse
from abc import ABC, abstractmethod
from dataclasses import dataclass

import librosa
import numpy as np

from ..segmentation import MusicSection

MOOD_LABELS: tuple[str, ...] = (
    "happy",
    "party",
    "energetic",
    "aggressive",
    "sad",
    "calm",
    "chill",
    "dramatic",
)

# Krumhansl-Schmuckler major/minor key profiles for mode estimation.
_MAJOR_PROFILE = np.array(
    [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88],
    dtype=np.float64,
)
_MINOR_PROFILE = np.array(
    [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17],
    dtype=np.float64,
)
_MAJOR_PROFILE /= np.linalg.norm(_MAJOR_PROFILE)
_MINOR_PROFILE /= np.linalg.norm(_MINOR_PROFILE)


@dataclass(frozen=True)
class SectionMoodResult:
    index: int
    start: float
    end: float
    mood: str
    confidence: float
    bpm: float
    energy: float
    mode: str
    scores: dict[str, float]


def clamp01(value: float) -> float:
    return float(max(0.0, min(1.0, value)))


def estimate_mode_librosa(y_seg: np.ndarray, sr: int) -> tuple[str, float]:
    """Return ('major'|'minor', major_advantage in [-1, 1])."""
    chroma = librosa.feature.chroma_cqt(y=y_seg, sr=sr)
    chroma_mean = np.mean(chroma, axis=1)
    norm = float(np.linalg.norm(chroma_mean))
    if norm < 1e-6:
        return "major", 0.0
    chroma_vec = chroma_mean / norm

    major_best = max(
        float(np.dot(chroma_vec, np.roll(_MAJOR_PROFILE, shift)))
        for shift in range(12)
    )
    minor_best = max(
        float(np.dot(chroma_vec, np.roll(_MINOR_PROFILE, shift)))
        for shift in range(12)
    )
    diff = major_best - minor_best
    return ("major" if diff >= 0.0 else "minor"), float(np.clip(diff * 4.0, -1.0, 1.0))


def score_moods_from_features(
    *,
    energy: float,
    rel_energy: float,
    bpm: float,
    danceability: float,
    brightness: float,
    percussiveness: float,
    roughness: float,
    major_score: float,
    dynamic_range: float,
) -> tuple[str, float, dict[str, float]]:
    """
    Map normalized acoustic descriptors into mood probabilities.
    All inputs are in [0, 1] except bpm (beats/min) and major_score ([-1, 1]).
    """
    tempo_fast = clamp01((bpm - 80.0) / 70.0)
    tempo_slow = 1.0 - tempo_fast
    is_major = clamp01((major_score + 1.0) * 0.5)
    is_minor = 1.0 - is_major

    arousal = clamp01(0.55 * rel_energy + 0.45 * energy)

    raw_scores: dict[str, float] = {
        "happy": (
            0.34 * is_major
            + 0.24 * brightness
            + 0.22 * arousal
            + 0.20 * tempo_fast
            - 0.18 * roughness
        ),
        "party": (
            0.34 * danceability
            + 0.28 * percussiveness
            + 0.22 * arousal
            + 0.16 * tempo_fast
        ),
        "energetic": (
            0.36 * arousal
            + 0.26 * tempo_fast
            + 0.22 * percussiveness
            + 0.16 * brightness
        ),
        "aggressive": (
            0.34 * roughness
            + 0.30 * arousal
            + 0.20 * is_minor
            + 0.16 * percussiveness
        ),
        "sad": (
            0.38 * is_minor
            + 0.28 * (1.0 - arousal)
            + 0.20 * tempo_slow
            + 0.14 * (1.0 - brightness)
        ),
        "calm": (
            0.40 * (1.0 - arousal)
            + 0.25 * (1.0 - percussiveness)
            + 0.20 * (1.0 - roughness)
            + 0.15 * tempo_slow
        ),
        "chill": (
            0.32 * (1.0 - arousal)
            + 0.26 * danceability
            + 0.22 * (1.0 - roughness)
            + 0.20 * is_major
        ),
        "dramatic": (
            0.34 * dynamic_range
            + 0.26 * is_minor
            + 0.24 * arousal
            + 0.16 * (1.0 - danceability)
        ),
    }

    keys = list(raw_scores.keys())
    vals = np.array([raw_scores[k] for k in keys], dtype=np.float64)
    shifted = (vals - np.max(vals)) * 6.0
    exp_vals = np.exp(shifted)
    probs = exp_vals / (np.sum(exp_vals) + 1e-9)

    scores = {k: round(float(p), 3) for k, p in zip(keys, probs)}
    best_idx = int(np.argmax(vals))
    best_mood = keys[best_idx]
    confidence = round(float(np.clip(probs[best_idx] * 2.2, 0.25, 0.99)), 3)
    return best_mood, confidence, scores


class MoodStrategy(ABC):
    name: str

    def validate_args(
        self,
        args: argparse.Namespace,
        parser: argparse.ArgumentParser,
    ) -> None:
        pass

    @abstractmethod
    def classify(
        self,
        y: np.ndarray,
        sr: int,
        sections: list[MusicSection],
        *,
        args: argparse.Namespace,
    ) -> tuple[str, bool, list[SectionMoodResult]]:
        """Return (backend_name, essentia_available, results)."""
        pass
