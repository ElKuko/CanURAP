"""Data structures passed between the prep pipeline and the scorer."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class LineFeatures:
    """Cached analysis of a single line of audio.

    Produced once per reference line at prep time (spec §3.3) and on the fly for
    each player chunk at runtime. Both sides are produced by the same extractor
    so that scoring a stem against itself is exactly symmetric.
    """

    onsets: np.ndarray  # shape (K,), seconds from line start
    pitch_semitones: np.ndarray  # shape (T,), NaN where unvoiced
    mfcc: np.ndarray  # shape (n_mfcc, T), CMVN-normalized
    rms: np.ndarray  # shape (T,), from peak-normalized audio
    duration: float  # seconds
    sr: int  # analysis sample rate the features were computed at
    hop_length: int
    is_silent: bool = False

    @property
    def n_frames(self) -> int:
        return int(self.rms.shape[0])

    @property
    def voiced_fraction(self) -> float:
        if self.pitch_semitones.size == 0:
            return 0.0
        return float(np.mean(np.isfinite(self.pitch_semitones)))

    def frame_times(self) -> np.ndarray:
        return np.arange(self.n_frames) * (self.hop_length / self.sr)

    def assert_compatible(self, other: "LineFeatures") -> None:
        if self.sr != other.sr or self.hop_length != other.hop_length:
            raise ValueError(
                "feature framing mismatch: "
                f"({self.sr} Hz, hop {self.hop_length}) vs "
                f"({other.sr} Hz, hop {other.hop_length}). Reference features "
                "must be re-extracted when the analysis config changes."
            )
        if self.mfcc.shape[0] != other.mfcc.shape[0]:
            raise ValueError(
                f"MFCC dimension mismatch: {self.mfcc.shape[0]} vs {other.mfcc.shape[0]}"
            )

    # ---- Persistence (spec §3.3: cached as npz) ---------------------------
    def save(self, path: str | Path) -> None:
        np.savez_compressed(
            path,
            onsets=self.onsets,
            pitch_semitones=self.pitch_semitones,
            mfcc=self.mfcc,
            rms=self.rms,
            duration=np.asarray(self.duration, dtype=np.float64),
            sr=np.asarray(self.sr, dtype=np.int64),
            hop_length=np.asarray(self.hop_length, dtype=np.int64),
            is_silent=np.asarray(self.is_silent, dtype=bool),
        )

    @classmethod
    def load(cls, path: str | Path) -> "LineFeatures":
        with np.load(path) as data:
            return cls(
                onsets=data["onsets"],
                pitch_semitones=data["pitch_semitones"],
                mfcc=data["mfcc"],
                rms=data["rms"],
                duration=float(data["duration"]),
                sr=int(data["sr"]),
                hop_length=int(data["hop_length"]),
                is_silent=bool(data["is_silent"]),
            )


@dataclass(frozen=True)
class LineScore:
    """Result of scoring one line (spec §5.4)."""

    total: float  # 0-100
    timing: float  # 0-weight_timing
    tone: float  # 0-weight_tone
    loudness: float  # 0-weight_loudness
    label: str  # spec §5.5 tier
    detail: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "total": self.total,
            "timing": self.timing,
            "tone": self.tone,
            "loudness": self.loudness,
            "label": self.label,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class VerseScore:
    """Duration-weighted aggregate over a verse (spec §5.4)."""

    total: float  # 0-100, after the fairness curve
    raw: float  # 0-100, before the curve
    lines: tuple[LineScore, ...]
    timing: float  # duration-weighted component means, on their own scales
    tone: float
    loudness: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "total": self.total,
            "raw": self.raw,
            "timing": self.timing,
            "tone": self.tone,
            "loudness": self.loudness,
            "lines": [line.to_dict() for line in self.lines],
        }
