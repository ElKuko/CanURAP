"""Tunable scoring parameters.

Spec §8.7: every threshold used by the scoring algorithm lives here so it can be
tuned during playtesting without touching the DSP code. `ScoringConfig` is
frozen; use `replace()` or `ScoringConfig.from_dict()` to derive variants.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from typing import Any

# Config fields that change the *contents* of extracted features. Cached
# reference features (spec §3.3) are only comparable to a player chunk analysed
# with the same values, so the prep manifest records a fingerprint over these
# and the loader refuses stale caches. Scoring-only knobs (weights, falloff
# thresholds, the verse curve) are deliberately absent: those are meant to be
# retuned during playtesting without re-running prep.
FEATURE_CONFIG_FIELDS: tuple[str, ...] = (
    "analysis_sr",
    "hop_length",
    "frame_length",
    "rms_window_ms",
    "highpass_hz",
    "highpass_order",
    "silence_peak_threshold",
    "silence_rms_threshold",
    "onset_delta",
    "onset_backtrack",
    "pitch_fmin_hz",
    "pitch_fmax_hz",
    "pitch_resolution",
    "pitch_n_thresholds",
    "n_mfcc",
)


@dataclass(frozen=True)
class ScoringConfig:
    # ---- Analysis framing -------------------------------------------------
    # Capture happens at 44.1 kHz (spec §4); analysis is done at a lower rate
    # because vocal features live well below 11 kHz and pYIN cost scales with
    # sample rate. Reference and player audio MUST use identical settings.
    analysis_sr: int = 22050
    hop_length: int = 220  # ~10 ms at 22.05 kHz (spec §3.3)
    frame_length: int = 1024
    rms_window_ms: float = 50.0  # spec §5.3

    # ---- Preprocessing ----------------------------------------------------
    # High-pass removes rumble and most instrumental bleed below the vocal
    # fundamental before onset detection (spec §8.5).
    highpass_hz: float = 80.0
    highpass_order: int = 4

    # ---- Silence gate (spec §5.1, §8.4) -----------------------------------
    # Applied to preprocessed, pre-normalization audio. Both thresholds must be
    # cleared for the line to count as an attempt.
    silence_peak_threshold: float = 0.005  # ~ -46 dBFS
    silence_rms_threshold: float = 0.002  # ~ -54 dBFS

    # ---- Component weights (spec §5) --------------------------------------
    weight_timing: float = 50.0
    weight_tone: float = 30.0
    weight_loudness: float = 20.0

    # ---- Timing (spec §5.1) -----------------------------------------------
    # Spec §5.1 step 2 constrains alignment to +/-400 ms. That search is split
    # in two: how far a *global* lateness/earliness is searched for, and how far
    # an individual onset may sit from its match once that offset is removed.
    # Without the global stage, a uniformly late take gets re-indexed onto its
    # neighbouring syllables and scores as if it were on time.
    onset_offset_search_ms: float = 400.0
    onset_align_window_ms: float = 300.0
    timing_perfect_ms: float = 50.0  # <= this scores 1.0
    timing_good_ms: float = 150.0  # falloff 1.0 -> timing_good_score
    timing_good_score: float = 0.4
    timing_miss_ms: float = 300.0  # falloff timing_good_score -> 0.0
    onset_delta: float = 0.06  # librosa peak-pick sensitivity
    onset_backtrack: bool = True
    # Spec §5.1 step 4 averages over *reference* onsets, i.e. it scores recall
    # only. Extra player onsets are free, so machine-gunning syllables earns
    # full timing marks. Raise this to fold in precision (the share of player
    # onsets that landed on a reference onset) and close that hole:
    #   fraction *= (1 - w) + w * precision
    # 0.0 reproduces the spec exactly; 1.0 makes timing a recall*precision
    # product. The identity invariant holds at any value.
    timing_precision_weight: float = 0.0

    # ---- Tone (spec §5.2) -------------------------------------------------
    pitch_fmin_hz: float = 65.4  # C2
    # C5. The spec's C6 ceiling is singing range; rap fundamentals sit far
    # below it, and pYIN's cost scales with the candidate grid up to fmax --
    # C6 -> C5 is a ~2x speedup for a ~0.006 change in voiced fraction.
    pitch_fmax_hz: float = 523.25
    # pYIN grid coarseness / threshold count. Both trade accuracy the pitch
    # score cannot resolve (its tolerance is whole semitones) for latency.
    pitch_resolution: float = 0.15
    pitch_n_thresholds: int = 50
    pitch_semitone_tolerance: float = 4.0  # denominator of the pitch score
    # Below this voiced fraction in the reference, the pitch sub-score is
    # progressively down-weighted in favour of MFCC similarity (spec §5.2a).
    pitch_min_voiced_fraction: float = 0.20
    n_mfcc: int = 13
    mfcc_cosine_floor: float = 0.50  # maps to 0.0
    mfcc_cosine_ceiling: float = 0.95  # maps to 1.0
    # Sakoe-Chiba band as a fraction of sequence length. Stops DTW from finding
    # pathological alignments between unrelated contours.
    dtw_band_rad: float = 0.25

    # ---- Verse aggregation (spec §5.4) ------------------------------------
    verse_curve_exponent: float = 0.85

    def __post_init__(self) -> None:
        if self.analysis_sr <= 0:
            raise ValueError("analysis_sr must be positive")
        if self.hop_length <= 0:
            raise ValueError("hop_length must be positive")
        if not 0.0 <= self.timing_good_score <= 1.0:
            raise ValueError("timing_good_score must be in [0, 1]")
        if not self.timing_perfect_ms <= self.timing_good_ms <= self.timing_miss_ms:
            raise ValueError(
                "timing thresholds must satisfy perfect <= good <= miss"
            )
        if not 0.0 <= self.timing_precision_weight <= 1.0:
            raise ValueError("timing_precision_weight must be in [0, 1]")
        if self.pitch_fmin_hz >= self.pitch_fmax_hz:
            raise ValueError("pitch_fmin_hz must be < pitch_fmax_hz")
        if self.mfcc_cosine_floor >= self.mfcc_cosine_ceiling:
            raise ValueError("mfcc_cosine_floor must be < mfcc_cosine_ceiling")
        if not 0.0 < self.dtw_band_rad <= 1.0:
            raise ValueError("dtw_band_rad must be in (0, 1]")

    @property
    def total_weight(self) -> float:
        return self.weight_timing + self.weight_tone + self.weight_loudness

    @property
    def hop_seconds(self) -> float:
        return self.hop_length / self.analysis_sr

    @property
    def rms_frame_length(self) -> int:
        """RMS window in samples, forced odd-safe and >= hop."""
        n = int(round(self.rms_window_ms / 1000.0 * self.analysis_sr))
        return max(n, self.hop_length)

    # ---- Feature-cache identity -------------------------------------------
    def feature_config(self) -> dict[str, Any]:
        """The subset of settings that cached features depend on."""
        data = self.to_dict()
        return {name: data[name] for name in FEATURE_CONFIG_FIELDS}

    def feature_fingerprint(self) -> str:
        """Short digest of `feature_config`, stored in the song manifest."""
        blob = json.dumps(self.feature_config(), sort_keys=True).encode("utf-8")
        return hashlib.sha256(blob).hexdigest()[:16]

    # ---- Serialisation ----------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ScoringConfig":
        known = {f.name for f in fields(cls)}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"unknown config keys: {sorted(unknown)}")
        return cls(**data)

    @classmethod
    def load(cls, path: str | Path) -> "ScoringConfig":
        with open(path, "r", encoding="utf-8") as fh:
            return cls.from_dict(json.load(fh))

    def save(self, path: str | Path) -> None:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh, indent=2, sort_keys=True)
            fh.write("\n")

    def evolve(self, **changes: Any) -> "ScoringConfig":
        return replace(self, **changes)


DEFAULT_CONFIG = ScoringConfig()


# Feedback tiers, spec §5.5. Ordered by descending lower bound.
FEEDBACK_TIERS: tuple[tuple[float, str], ...] = (
    (90.0, "Perfect"),
    (75.0, "Great"),
    (55.0, "Good"),
    (30.0, "Off-beat"),
    (0.0, "Missed"),
)


def label_for_score(score: float) -> str:
    """Map a 0-100 line score to its feedback tier (spec §5.5)."""
    for threshold, label in FEEDBACK_TIERS:
        if score >= threshold:
            return label
    return FEEDBACK_TIERS[-1][1]
