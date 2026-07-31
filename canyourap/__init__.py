"""Can You Rap — scoring engine.

Public surface:

    from canyourap import score_line, extract_features, ScoringConfig

`score_line(player_chunk, reference_features) -> LineScore` is the pure
scoring function described in spec §5; everything else supports it.
"""

from .config import DEFAULT_CONFIG, FEEDBACK_TIERS, ScoringConfig, label_for_score
from .features import extract_features, is_silent, preprocess
from .scoring import (
    apply_verse_curve,
    onset_score_curve,
    score_line,
    score_loudness,
    score_timing,
    score_tone,
    score_verse,
)
from .types import LineFeatures, LineScore, VerseScore

__version__ = "0.1.0"

__all__ = [
    "DEFAULT_CONFIG",
    "FEEDBACK_TIERS",
    "LineFeatures",
    "LineScore",
    "ScoringConfig",
    "VerseScore",
    "apply_verse_curve",
    "extract_features",
    "is_silent",
    "label_for_score",
    "onset_score_curve",
    "preprocess",
    "score_line",
    "score_loudness",
    "score_timing",
    "score_tone",
    "score_verse",
]
