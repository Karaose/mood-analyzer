from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any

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

# Essentia Discogs-EffNet head file candidates and positive class index
_ESSENTIA_TF_HEADS: dict[str, tuple[tuple[str, ...], int]] = {
    "happy": (("mood_happy-discogs-effnet-1.pb", "mood_happy.pb"), 0),
    "sad": (("mood_sad-discogs-effnet-1.pb", "mood_sad.pb"), 1),
    "party": (("mood_party-discogs-effnet-1.pb", "mood_party.pb"), 1),
    "chill": (("mood_relaxed-discogs-effnet-1.pb", "mood_relaxed.pb"), 1),
    "aggressive": (("mood_aggressive-discogs-effnet-1.pb", "mood_aggressive.pb"), 0),
    "calm": (("mood_acoustic-discogs-effnet-1.pb", "mood_acoustic.pb"), 0),
    "energetic": (("mood_electronic-discogs-effnet-1.pb", "mood_electronic.pb"), 0),
}

def _import_essentia() -> Any | None:
    try:
        import essentia.standard as es  # type: ignore[import-not-found]

        return es
    except Exception:
        return None

def _extract_effnet_patches(seg_16k: np.ndarray) -> np.ndarray:
    """
    Compute 128x96 log-mel patches matching Essentia's Discogs-EffNet frontend
    (16kHz, n_fft=512, hop=256, 96 mel bands, log10(10000 * mel + 1)).
    """
    mel = librosa.feature.melspectrogram(
        y=seg_16k,
        sr=16000,
        n_fft=512,
        hop_length=256,
        n_mels=96,
        fmin=0.0,
        fmax=8000.0,
        power=2.0,
    )
    log_mel = np.log10(10000.0 * mel + 1.0).T.astype(np.float32)

    patch_frames = 128
    patch_hop = 64
    if log_mel.shape[0] < patch_frames:
        pad = patch_frames - log_mel.shape[0]
        log_mel = np.pad(log_mel, ((0, pad), (0, 0)), mode="constant")

    patches = [
        log_mel[start : start + patch_frames]
        for start in range(0, log_mel.shape[0] - patch_frames + 1, patch_hop)
    ]
    return np.stack(patches, axis=0)

def _load_frozen_graph(pb_path: Path) -> Any:
    import tensorflow as tf  # type: ignore[import-not-found]

    graph_def = tf.compat.v1.GraphDef()
    with open(pb_path, "rb") as f:
        graph_def.ParseFromString(f.read())
    graph = tf.Graph()
    with graph.as_default():
        tf.import_graph_def(graph_def, name="")
    return graph

def _find_effnet_and_heads(
    models_dir: Path,
) -> tuple[Path, dict[str, tuple[Path, int]]] | None:
    effnet_candidates = (
        "discogs-effnet-bs64-1.pb",
        "discogs-effnet-bsdynamic-1.pb",
    )
    effnet_path = next(
        (models_dir / name for name in effnet_candidates if (models_dir / name).is_file()),
        None,
    )
    if effnet_path is None:
        return None

    head_models: dict[str, tuple[Path, int]] = {}
    for mood, (filenames, pos_idx) in _ESSENTIA_TF_HEADS.items():
        found = next(
            (models_dir / name for name in filenames if (models_dir / name).is_file()),
            None,
        )
        if found is not None:
            head_models[mood] = (found, pos_idx)

    if not head_models:
        return None

    return effnet_path, head_models

def _build_section_summary(
    sec: MusicSection,
    scores: dict[str, float],
    sr_analysis: int,
    y_analysis: np.ndarray,
) -> SectionMoodResult:
    best_mood = max(scores, key=lambda m: scores[m])
    confidence = round(float(scores[best_mood]), 3)

    sa = max(0, int(sec.start * sr_analysis))
    ea = min(len(y_analysis), int(sec.end * sr_analysis))
    seg_a = y_analysis[sa:ea]
    rms_val = float(np.sqrt(np.mean(seg_a**2))) if len(seg_a) > 0 else 0.0
    mode, _ = (
        estimate_mode_librosa(seg_a, sr_analysis)
        if len(seg_a) > 2048
        else ("major", 0.0)
    )
    onset_env = (
        librosa.onset.onset_strength(y=seg_a, sr=sr_analysis)
        if len(seg_a) > 2048
        else np.zeros(4)
    )
    tempo_arr = librosa.feature.tempo(onset_envelope=onset_env, sr=sr_analysis)
    bpm = (
        float(tempo_arr[0])
        if len(tempo_arr) > 0 and np.isfinite(tempo_arr[0])
        else 120.0
    )

    return SectionMoodResult(
        index=sec.index,
        start=sec.start,
        end=sec.end,
        mood=best_mood,
        confidence=confidence,
        bpm=round(bpm, 1),
        energy=round(clamp01(rms_val * 3.5), 3),
        mode=mode,
        scores=scores,
    )

def _classify_with_essentia_tf(
    es: Any,
    y_16k: np.ndarray,
    sections: list[MusicSection],
    models_dir: Path,
    sr_analysis: int,
    y_analysis: np.ndarray,
) -> list[SectionMoodResult] | None:
    found = _find_effnet_and_heads(models_dir)
    if found is None or not hasattr(es, "TensorflowPredictEffnetDiscogs"):
        return None

    effnet_path, head_models = found
    embedding_model = es.TensorflowPredictEffnetDiscogs(
        graphFilename=str(effnet_path),
        output="PartitionedCall:1",
    )
    classifiers = {
        mood: (
            es.TensorflowPredict2D(
                graphFilename=str(head_path),
                output="model/Softmax",
            ),
            pos_idx,
        )
        for mood, (head_path, pos_idx) in head_models.items()
    }

    results: list[SectionMoodResult] = []
    for sec in sections:
        s16 = max(0, int(sec.start * 16000))
        e16 = min(len(y_16k), int(sec.end * 16000))
        seg16 = y_16k[s16:e16].astype(np.float32)
        if len(seg16) < 16000:
            seg16 = np.pad(seg16, (0, max(0, 16000 - len(seg16))))

        embeddings = embedding_model(seg16)
        scores: dict[str, float] = {}
        for mood, (clf, pos_idx) in classifiers.items():
            preds = np.asarray(clf(embeddings), dtype=np.float64)
            positive_prob = (
                float(np.mean(preds[:, pos_idx]))
                if preds.ndim == 2 and preds.shape[1] > pos_idx
                else float(np.mean(preds))
            )
            scores[mood] = round(clamp01(positive_prob), 3)

        results.append(_build_section_summary(sec, scores, sr_analysis, y_analysis))

    return results

def _classify_with_tf_native(
    y_16k: np.ndarray,
    sections: list[MusicSection],
    models_dir: Path,
    sr_analysis: int,
    y_analysis: np.ndarray,
) -> list[SectionMoodResult] | None:
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    try:
        import tensorflow as tf  # type: ignore[import-not-found]
    except Exception:
        return None

    found = _find_effnet_and_heads(models_dir)
    if found is None:
        return None

    effnet_path, head_models = found
    effnet_graph = _load_frozen_graph(effnet_path)
    effnet_in = effnet_graph.get_tensor_by_name("serving_default_melspectrogram:0")
    effnet_out = effnet_graph.get_tensor_by_name("PartitionedCall:1")
    fixed_batch = effnet_in.shape[0]

    section_embeddings: list[np.ndarray] = []
    with tf.compat.v1.Session(graph=effnet_graph) as sess:
        for sec in sections:
            s16 = max(0, int(sec.start * 16000))
            e16 = min(len(y_16k), int(sec.end * 16000))
            seg16 = y_16k[s16:e16].astype(np.float32)
            if len(seg16) < 16000:
                seg16 = np.pad(seg16, (0, max(0, 16000 - len(seg16))))

            patches = _extract_effnet_patches(seg16)
            n_patches = patches.shape[0]
            if fixed_batch is not None:
                bs = int(fixed_batch)
                embs_list: list[np.ndarray] = []
                for offset in range(0, n_patches, bs):
                    chunk = patches[offset : offset + bs]
                    real_len = chunk.shape[0]
                    if real_len < bs:
                        pad = np.zeros((bs - real_len, 128, 96), dtype=np.float32)
                        chunk = np.concatenate([chunk, pad], axis=0)
                    out = sess.run(effnet_out, feed_dict={effnet_in: chunk})
                    embs_list.append(out[:real_len])
                section_embeddings.append(np.concatenate(embs_list, axis=0))
            else:
                out = sess.run(effnet_out, feed_dict={effnet_in: patches})
                section_embeddings.append(out)

    per_section_scores: list[dict[str, float]] = [{} for _ in sections]
    for mood, (head_path, pos_idx) in head_models.items():
        head_graph = _load_frozen_graph(head_path)
        head_in = head_graph.get_tensor_by_name("model/Placeholder:0")
        head_out = head_graph.get_tensor_by_name("model/Softmax:0")
        with tf.compat.v1.Session(graph=head_graph) as sess:
            for idx, embs in enumerate(section_embeddings):
                preds = np.asarray(
                    sess.run(head_out, feed_dict={head_in: embs}),
                    dtype=np.float64,
                )
                positive_prob = (
                    float(np.mean(preds[:, pos_idx]))
                    if preds.ndim == 2 and preds.shape[1] > pos_idx
                    else float(np.mean(preds))
                )
                per_section_scores[idx][mood] = round(clamp01(positive_prob), 3)

    return [
        _build_section_summary(sec, scores, sr_analysis, y_analysis)
        for sec, scores in zip(sections, per_section_scores)
    ]


def _classify_with_essentia_dsp(
    es: Any,
    y: np.ndarray,
    sr: int,
    sections: list[MusicSection],
) -> list[SectionMoodResult]:
    key_extractor = es.KeyExtractor()
    rhythm_extractor = es.RhythmExtractor2013(method="degara")
    danceability_extractor = es.Danceability()
    dynamic_complexity = es.DynamicComplexity()
    centroid_extractor = es.SpectralCentroidTime(sampleRate=float(sr))
    zcr_extractor = es.ZeroCrossingRate()

    seg_energies: list[float] = []
    raw_items: list[dict[str, float | str]] = []

    for sec in sections:
        s_idx = max(0, int(sec.start * sr))
        e_idx = min(len(y), int(sec.end * sr))
        seg = y[s_idx:e_idx].astype(np.float32)
        if len(seg) < 2048:
            seg = np.pad(seg, (0, 2048 - len(seg)))

        rms_val = float(np.sqrt(np.mean(seg**2)))
        seg_energies.append(rms_val)

        _, scale, key_strength = key_extractor(seg)
        major_score = (
            float(key_strength)
            if str(scale).lower() == "major"
            else -float(key_strength)
        )

        bpm, _, _, _, _ = rhythm_extractor(seg)
        dance_val, _ = danceability_extractor(seg)
        dyn_val, _ = dynamic_complexity(seg)
        centroid = float(centroid_extractor(seg))
        zcr = float(zcr_extractor(seg))

        y_harm, y_perc = librosa.effects.hpss(seg)
        perc_ratio = float(
            np.sum(y_perc**2) / (np.sum(y_harm**2) + np.sum(y_perc**2) + 1e-9)
        )

        raw_items.append(
            {
                "rms": rms_val,
                "bpm": float(bpm) if np.isfinite(bpm) and bpm > 20 else 120.0,
                "danceability": clamp01(float(dance_val) / 2.2),
                "brightness": clamp01(centroid / (sr * 0.22)),
                "percussiveness": clamp01(perc_ratio * 2.2),
                "roughness": clamp01(zcr * 6.0),
                "major_score": float(np.clip(major_score, -1.0, 1.0)),
                "mode": "major" if major_score >= 0.0 else "minor",
                "dynamic_range": clamp01(float(dyn_val) / 8.0),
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


def classify_essentia(
    y: np.ndarray,
    sr: int,
    sections: list[MusicSection],
    *,
    essentia_models_dir: Path | None = None,
) -> tuple[str, bool, list[SectionMoodResult]]:
    es = _import_essentia()

    if essentia_models_dir is not None and essentia_models_dir.is_dir():
        y_16k = librosa.resample(y, orig_sr=sr, target_sr=16000) if sr != 16000 else y
        if es is not None:
            tf_results = _classify_with_essentia_tf(
                es,
                y_16k,
                sections,
                essentia_models_dir,
                sr,
                y,
            )
            if tf_results is not None:
                return "essentia-tf", True, tf_results

        native_tf_results = _classify_with_tf_native(
            y_16k,
            sections,
            essentia_models_dir,
            sr,
            y,
        )
        if native_tf_results is not None:
            return "essentia-tf", True, native_tf_results

    if es is not None:
        return "essentia-dsp", True, _classify_with_essentia_dsp(es, y, sr, sections)

    raise RuntimeError(
        "Essentia strategy requires either the Essentia Python package "
        "(Linux/macOS/WSL) or an --essentia-models folder containing "
        "discogs-effnet-bs64-1.pb and mood_*-discogs-effnet-1.pb with TensorFlow installed."
    )


class EssentiaMoodStrategy(MoodStrategy):
    name = "essentia"

    def validate_args(
        self,
        args: argparse.Namespace,
        parser: argparse.ArgumentParser,
    ) -> None:
        es = _import_essentia()
        models_dir: Path | None = args.essentia_models
        if es is None and (models_dir is None or not models_dir.resolve().is_dir()):
            parser.error(
                "--engine essentia requires --essentia-models <folder> when native "
                "essentia is not installed."
            )

    def classify(
        self,
        y: np.ndarray,
        sr: int,
        sections: list[MusicSection],
        *,
        args: argparse.Namespace,
    ) -> tuple[str, bool, list[SectionMoodResult]]:
        models_dir = args.essentia_models.resolve() if args.essentia_models else None
        return classify_essentia(
            y,
            sr,
            sections,
            essentia_models_dir=models_dir,
        )
