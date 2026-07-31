"""Feature extraction for reference stems and player chunks (spec §3.3).

Both sides of the comparison go through `extract_features`, which guarantees the
"artist's stem scored against itself is a perfect 100" invariant from spec §9.
"""

from __future__ import annotations

import numpy as np
import scipy.signal

from .config import DEFAULT_CONFIG, ScoringConfig
from .types import LineFeatures

_A4_HZ = 440.0


def to_mono(y: np.ndarray) -> np.ndarray:
    y = np.asarray(y, dtype=np.float64)
    if y.ndim == 1:
        return y
    if y.ndim == 2:
        # Accept both (channels, samples) and (samples, channels).
        axis = 0 if y.shape[0] <= y.shape[1] else 1
        return y.mean(axis=axis)
    raise ValueError(f"expected 1-D or 2-D audio, got shape {y.shape}")


def preprocess(
    y: np.ndarray, sr: int, config: ScoringConfig = DEFAULT_CONFIG
) -> np.ndarray:
    """Mono -> resample to analysis rate -> DC removal -> high-pass.

    The high-pass is the cheap half of spec §8.5: it strips rumble and the bulk
    of low-frequency instrumental bleed before onset detection.
    """
    import librosa

    y = to_mono(y)
    if y.size == 0:
        return y.astype(np.float64)

    if sr != config.analysis_sr:
        y = librosa.resample(y, orig_sr=sr, target_sr=config.analysis_sr)

    y = y - float(np.mean(y))

    # Butterworth needs a few periods of signal to be stable; skip on stubs.
    min_len = 3 * (config.highpass_order + 1)
    if y.size > min_len and config.highpass_hz > 0:
        sos = scipy.signal.butter(
            config.highpass_order,
            config.highpass_hz,
            btype="highpass",
            fs=config.analysis_sr,
            output="sos",
        )
        y = scipy.signal.sosfiltfilt(sos, y)

    return np.ascontiguousarray(y, dtype=np.float64)


def is_silent(y: np.ndarray, config: ScoringConfig = DEFAULT_CONFIG) -> bool:
    """Spec §5.1 / §8.4: did the player produce any vocal energy at all?

    Evaluated on preprocessed but *not* normalized audio — peak normalization
    would turn a hiss floor into a full-scale signal.
    """
    if y.size == 0:
        return True
    peak = float(np.max(np.abs(y)))
    rms = float(np.sqrt(np.mean(np.square(y))))
    return peak < config.silence_peak_threshold or rms < config.silence_rms_threshold


def peak_normalize(y: np.ndarray) -> np.ndarray:
    """Spec §5.3 / §8.3: absolute level is meaningless, only shape is scored."""
    if y.size == 0:
        return y
    peak = float(np.max(np.abs(y)))
    if peak <= 0.0:
        return y
    return y / peak


def hz_to_semitones(f0: np.ndarray) -> np.ndarray:
    """Convert Hz to semitones relative to A4. Non-positive -> NaN (unvoiced)."""
    f0 = np.asarray(f0, dtype=np.float64)
    out = np.full(f0.shape, np.nan, dtype=np.float64)
    valid = np.isfinite(f0) & (f0 > 0)
    out[valid] = 12.0 * np.log2(f0[valid] / _A4_HZ)
    return out


def extract_onsets(
    y: np.ndarray, config: ScoringConfig = DEFAULT_CONFIG
) -> np.ndarray:
    """Syllable-level onset times in seconds (spec §5.1 step 1)."""
    import librosa

    if y.size < config.frame_length:
        return np.zeros(0, dtype=np.float64)

    envelope = librosa.onset.onset_strength(
        y=y,
        sr=config.analysis_sr,
        hop_length=config.hop_length,
        n_fft=config.frame_length,
        aggregate=np.median,
    )
    onsets = librosa.onset.onset_detect(
        onset_envelope=envelope,
        sr=config.analysis_sr,
        hop_length=config.hop_length,
        backtrack=config.onset_backtrack,
        delta=config.onset_delta,
        units="time",
    )
    return np.asarray(onsets, dtype=np.float64)


def extract_pitch_semitones(
    y: np.ndarray, config: ScoringConfig = DEFAULT_CONFIG
) -> np.ndarray:
    """Per-frame pitch in semitones, NaN where unvoiced (spec §5.2a)."""
    import librosa

    if y.size < config.frame_length:
        return np.zeros(0, dtype=np.float64)

    f0, _voiced_flag, _voiced_prob = librosa.pyin(
        y=y,
        fmin=config.pitch_fmin_hz,
        fmax=config.pitch_fmax_hz,
        sr=config.analysis_sr,
        frame_length=config.frame_length,
        hop_length=config.hop_length,
        resolution=config.pitch_resolution,
        n_thresholds=config.pitch_n_thresholds,
        fill_na=np.nan,
    )
    return hz_to_semitones(f0)


def extract_mfcc(y: np.ndarray, config: ScoringConfig = DEFAULT_CONFIG) -> np.ndarray:
    """CMVN-normalized MFCCs (spec §5.2b).

    Per-recording mean/variance normalization removes mic coloration and gain,
    so timbre is compared rather than channel.
    """
    import librosa

    if y.size < config.frame_length:
        return np.zeros((config.n_mfcc, 0), dtype=np.float64)

    mfcc = librosa.feature.mfcc(
        y=y,
        sr=config.analysis_sr,
        n_mfcc=config.n_mfcc,
        n_fft=config.frame_length,
        hop_length=config.hop_length,
    ).astype(np.float64)

    mean = mfcc.mean(axis=1, keepdims=True)
    std = mfcc.std(axis=1, keepdims=True)
    std[std < 1e-9] = 1.0
    return (mfcc - mean) / std


def extract_rms(y: np.ndarray, config: ScoringConfig = DEFAULT_CONFIG) -> np.ndarray:
    """Loudness envelope from peak-normalized audio (spec §5.3)."""
    import librosa

    if y.size == 0:
        return np.zeros(0, dtype=np.float64)

    y_norm = peak_normalize(y)
    rms = librosa.feature.rms(
        y=y_norm,
        frame_length=config.rms_frame_length,
        hop_length=config.hop_length,
    )
    return np.asarray(rms[0], dtype=np.float64)


def extract_features(
    y: np.ndarray,
    sr: int,
    config: ScoringConfig = DEFAULT_CONFIG,
    preprocessed: bool = False,
) -> LineFeatures:
    """Full feature bundle for one line of audio.

    Set `preprocessed=True` when `y` has already been through `preprocess` at
    the analysis sample rate.
    """
    y = to_mono(y) if preprocessed else preprocess(y, sr, config)
    duration = y.size / config.analysis_sr

    silent = is_silent(y, config)
    if silent:
        # Nothing downstream should touch these, but keep shapes coherent.
        return LineFeatures(
            onsets=np.zeros(0, dtype=np.float64),
            pitch_semitones=np.zeros(0, dtype=np.float64),
            mfcc=np.zeros((config.n_mfcc, 0), dtype=np.float64),
            rms=np.zeros(0, dtype=np.float64),
            duration=duration,
            sr=config.analysis_sr,
            hop_length=config.hop_length,
            is_silent=True,
        )

    onsets = extract_onsets(y, config)
    pitch = extract_pitch_semitones(y, config)
    mfcc = extract_mfcc(y, config)
    rms = extract_rms(y, config)

    # librosa centers every transform on the same hop grid, but guard against
    # off-by-one drift between transforms so downstream indexing is safe.
    n = min(pitch.size, mfcc.shape[1], rms.size)
    if n > 0:
        pitch = pitch[:n]
        mfcc = mfcc[:, :n]
        rms = rms[:n]

    return LineFeatures(
        onsets=onsets,
        pitch_semitones=pitch,
        mfcc=mfcc,
        rms=rms,
        duration=duration,
        sr=config.analysis_sr,
        hop_length=config.hop_length,
        is_silent=False,
    )
