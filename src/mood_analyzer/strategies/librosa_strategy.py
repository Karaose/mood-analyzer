# Librosa-based mood classification strategy
# Only used when Essentia is not available

from __future__ import annotations

import argparse

import librosa
import numpy as np

from ..segmentation import MusicSection
from .base import (
    MoodStrategy,
    SectionMoodResult,
    clamp01,
    estimate_mode_librosa,
    score_moods_from_features,
)

def classify_librosa(
    y: np.ndarray,
    sr: int,
    sections: list[MusicSection],
) -> list[SectionMoodResult]:
    seg_energies: list[float] = []
    raw_items: list[dict[str, float | str]] = []

    for sec in sections:
        s_idx = max(0, int(sec.start * sr))
        e_idx = min(len(y), int(sec.end * sr))
        seg = y[s_idx:e_idx]
        if len(seg) < 2048:
            seg = np.pad(seg, (0, 2048 - len(seg)))

        rms_frames = librosa.feature.rms(y=seg)[0]
        rms_val = float(np.mean(rms_frames))
        rms_std = float(np.std(rms_frames))
        seg_energies.append(rms_val)

        onset_env = librosa.onset.onset_strength(y=seg, sr=sr)
        tempo_arr = librosa.feature.tempo(onset_envelope=onset_env, sr=sr)
        bpm = (
            float(tempo_arr[0])
            if len(tempo_arr) > 0 and np.isfinite(tempo_arr[0])
            else 120.0
        )

        ac = librosa.autocorrelate(onset_env, max_size=min(len(onset_env), 128))
        if len(ac) > 8 and ac[0] > 1e-6:
            pulse_clarity = float(np.max(ac[4:]) / ac[0])
        else:
            pulse_clarity = 0.35

        mode, major_score = estimate_mode_librosa(seg, sr)

        y_harm, y_perc = librosa.effects.hpss(seg)
        harm_e = float(np.sum(y_harm**2))
        perc_e = float(np.sum(y_perc**2))
        perc_ratio = perc_e / (harm_e + perc_e + 1e-9)

        centroid = float(np.mean(librosa.feature.spectral_centroid(y=seg, sr=sr)))
        zcr = float(np.mean(librosa.feature.zero_crossing_rate(y=seg)))
        flatness = float(np.mean(librosa.feature.spectral_flatness(y=seg)))

        raw_items.append(
            {
                "rms": rms_val,
                "bpm": bpm,
                "danceability": clamp01(pulse_clarity * 1.45),
                "brightness": clamp01(centroid / (sr * 0.22)),
                "percussiveness": clamp01(perc_ratio * 2.2),
                "roughness": clamp01(zcr * 4.5 + flatness * 2.5),
                "major_score": major_score,
                "mode": mode,
                "dynamic_range": clamp01((rms_std / (rms_val + 1e-6)) * 1.3),
            }
        )

    e_min = min(seg_energies) if seg_energies else 0.0
    e_max = max(seg_energies) if seg_energies else 1.0
    e_span = max(1e-6, e_max - e_min)

    results: list[SectionMoodResult] = []
    for sec, item in zip(sections, raw_items):
        rms_val = float(item["rms"])
        rel_energy = (
            clamp01((rms_val - e_min) / e_span)
            if len(sections) > 1
            else clamp01(rms_val * 3.5)
        )
        abs_energy = clamp01(rms_val * 3.5)

        mood, confidence, scores = score_moods_from_features(
            energy=abs_energy,
            rel_energy=rel_energy,
            bpm=float(item["bpm"]),
            danceability=float(item["danceability"]),
            brightness=float(item["brightness"]),
            percussiveness=float(item["percussiveness"]),
            roughness=float(item["roughness"]),
            major_score=float(item["major_score"]),
            dynamic_range=float(item["dynamic_range"]),
        )
        results.append(
            SectionMoodResult(
                index=sec.index,
                start=sec.start,
                end=sec.end,
                mood=mood,
                confidence=confidence,
                bpm=round(float(item["bpm"]), 1),
                energy=round(abs_energy, 3),
                mode=str(item["mode"]),
                scores=scores,
            )
        )

    return results

class LibrosaMoodStrategy(MoodStrategy):
    name = "librosa"

    def classify(
        self,
        y: np.ndarray,
        sr: int,
        sections: list[MusicSection],
        *,
        args: argparse.Namespace,
    ) -> tuple[str, bool, list[SectionMoodResult]]:
        del args
        return "librosa-dsp", False, classify_librosa(y, sr, sections)
