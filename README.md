# Karaose Mood Analyzer

External Python pipeline for `karaose-editor` (`Generate -> Mood`).

## Pipeline

1. **Stage 1 (`librosa`)**: Decodes song audio via `ffmpeg` and splits the track into musically coherent sections using beat-synchronous CQT chroma, MFCCs, spectral contrast, RMS energy, recurrence-matrix smoothing, and agglomerative clustering.
2. **Stage 2 (`essentia` -> `librosa-dsp` fallback)**:
   - **`essentia-tf`**: When `essentia-tensorflow` is installed (Linux/macOS/WSL) and `--essentia-models` points to a folder with `discogs-effnet-bs64-1.pb` and `mood_*.pb` heads (`mood_happy`, `mood_sad`, `mood_party`, `mood_relaxed`, `mood_aggressive`, `mood_acoustic`, `mood_electronic`), classifies each section using Essentia neural mood models.
   - **`essentia-dsp`**: When `essentia` is installed without `.pb` models, uses Essentia DSP extractors (`KeyExtractor`, `RhythmExtractor2013`, `Danceability`, `DynamicComplexity`, `SpectralCentroidTime`, `ZeroCrossingRate`).
   - **`librosa-dsp`**: Automatic cross-platform fallback on Windows (where native Essentia pip wheels are unavailable) using matching MIR descriptors (tempo, onset-autocorrelation danceability, Krumhansl-Schmuckler major/minor mode, HPSS percussiveness, spectral brightness/roughness, and relative energy).

## Output

Produces section mood tags formatted as WebSocket `message.json` nodes (`MOOD:happy`, `MOOD:sad`, `MOOD:party`, `MOOD:energetic`, `MOOD:chill`, `MOOD:calm`, `MOOD:aggressive`, `MOOD:dramatic`).
