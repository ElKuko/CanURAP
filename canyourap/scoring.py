"""The scoring algorithm (spec §5).

`score_line` is a pure function: given a player's audio chunk for one line and
the cached reference features for that line, it returns a `LineScore`. It has no
I/O, no global state and no dependency on playback, which is what makes the
spec §9 validation tests possible.
"""

from __future__ import annotations

from typing import Any, Iterable, Sequence

import numpy as np

from .alignment import (
    OnsetMatch,
    align_onsets,
    build_time_map,
    dtw_path,
    estimate_global_offset,
)
from .config import DEFAULT_CONFIG, ScoringConfig, label_for_score
from .features import extract_features
from .types import LineFeatures, LineScore, VerseScore

_EPS = 1e-12


# ---------------------------------------------------------------------------
# Timing (spec §5.1)
# ---------------------------------------------------------------------------


def onset_score_curve(
    abs_deviation_s: np.ndarray | float, config: ScoringConfig = DEFAULT_CONFIG
) -> np.ndarray:
    """Map absolute onset deviation (seconds) to [0, 1].

    Piecewise linear through the spec's breakpoints:
    <=50 ms -> 1.0, 150 ms -> 0.4, >=300 ms -> 0.0.
    """
    d_ms = np.abs(np.asarray(abs_deviation_s, dtype=np.float64)) * 1000.0
    xp = [0.0, config.timing_perfect_ms, config.timing_good_ms, config.timing_miss_ms]
    fp = [1.0, 1.0, config.timing_good_score, 0.0]
    return np.interp(d_ms, xp, fp, left=1.0, right=0.0)


def score_timing(
    reference: LineFeatures,
    player: LineFeatures,
    config: ScoringConfig = DEFAULT_CONFIG,
) -> tuple[float, list[OnsetMatch], dict[str, Any]]:
    """Onset accuracy. Returns (fraction in [0, 1], matches, diagnostics)."""
    window = config.onset_align_window_ms / 1000.0

    if reference.onsets.size == 0:
        # No syllables to hit. Nothing can be missed, so timing is not scored
        # against the player; the other components carry the line.
        return 1.0, [], {
            "n_reference_onsets": 0,
            "n_player_onsets": int(player.onsets.size),
            "n_matched": 0,
            "note": "reference line has no detected onsets",
        }

    score_fn = lambda d: onset_score_curve(d, config)  # noqa: E731

    # Stage 1: how late or early is the take as a whole?
    offset = estimate_global_offset(
        reference.onsets,
        player.onsets,
        max_offset=config.onset_offset_search_ms / 1000.0,
        score_fn=score_fn,
    )

    # Stage 2: correspondence is decided on offset-corrected times, so the
    # matcher cannot buy a better score by sliding onto neighbouring syllables.
    raw_matches = align_onsets(
        reference.onsets,
        player.onsets - offset,
        window=window,
        score_fn=score_fn,
    )

    # Stage 3: score the *true* deviations, offset included. Correspondence was
    # corrected; the player's lateness was not.
    matches = [
        match
        if match.player_index is None
        else match._replace(
            deviation=float(
                player.onsets[match.player_index] - reference.onsets[match.ref_index]
            )
        )
        for match in raw_matches
    ]

    per_onset = np.zeros(len(matches), dtype=np.float64)
    deviations_ms: list[float] = []
    for idx, match in enumerate(matches):
        if match.player_index is None:
            continue
        per_onset[idx] = float(onset_score_curve(abs(match.deviation), config))
        deviations_ms.append(match.deviation * 1000.0)

    fraction = float(np.mean(per_onset)) if per_onset.size else 0.0
    n_matched = len(deviations_ms)

    # Optional precision term (see ScoringConfig.timing_precision_weight).
    precision = (
        n_matched / float(player.onsets.size) if player.onsets.size else 0.0
    )
    if config.timing_precision_weight > 0.0:
        w = config.timing_precision_weight
        fraction *= (1.0 - w) + w * precision

    detail: dict[str, Any] = {
        "global_offset_ms": offset * 1000.0,
        "precision": precision,
        "n_reference_onsets": int(reference.onsets.size),
        "n_player_onsets": int(player.onsets.size),
        "n_matched": n_matched,
        "n_missed": int(reference.onsets.size) - n_matched,
        "mean_abs_deviation_ms": (
            float(np.mean(np.abs(deviations_ms))) if deviations_ms else None
        ),
        # A consistent sign here means the player is systematically ahead of or
        # behind the beat, which is the useful coaching signal.
        "median_signed_deviation_ms": (
            float(np.median(deviations_ms)) if deviations_ms else None
        ),
    }
    return fraction, matches, detail


# ---------------------------------------------------------------------------
# Tone (spec §5.2)
# ---------------------------------------------------------------------------


def _median_normalized_voiced(pitch_semitones: np.ndarray) -> np.ndarray:
    """Voiced frames only, shifted so the median sits at 0 (spec §5.2a, §8.2).

    Removes register differences: a deeper or higher voice than the artist's
    must not lose points for that alone.
    """
    voiced = pitch_semitones[np.isfinite(pitch_semitones)]
    if voiced.size == 0:
        return voiced
    return voiced - float(np.median(voiced))


def score_pitch(
    reference: LineFeatures,
    player: LineFeatures,
    config: ScoringConfig = DEFAULT_CONFIG,
) -> tuple[float | None, dict[str, Any]]:
    """Pitch-contour shape similarity. Returns (fraction or None, diagnostics)."""
    ref_c = _median_normalized_voiced(reference.pitch_semitones)
    play_c = _median_normalized_voiced(player.pitch_semitones)

    if ref_c.size < 2 or play_c.size < 2:
        return None, {
            "reference_voiced_frames": int(ref_c.size),
            "player_voiced_frames": int(play_c.size),
            "note": "not enough voiced frames to compare pitch",
        }

    path = dtw_path(
        ref_c[None, :], play_c[None, :], metric="euclidean", band_rad=config.dtw_band_rad
    )
    if path.size == 0:
        return None, {"note": "pitch alignment failed"}

    deviations = np.abs(ref_c[path[:, 0]] - play_c[path[:, 1]])
    mean_dev = float(np.mean(deviations))
    fraction = max(0.0, 1.0 - mean_dev / config.pitch_semitone_tolerance)

    return fraction, {
        "mean_semitone_deviation": mean_dev,
        "reference_voiced_frames": int(ref_c.size),
        "player_voiced_frames": int(play_c.size),
    }


def score_timbre(
    reference: LineFeatures,
    player: LineFeatures,
    config: ScoringConfig = DEFAULT_CONFIG,
) -> tuple[float | None, dict[str, Any]]:
    """Delivery/timbre similarity over CMVN MFCCs (spec §5.2b)."""
    ref_m, play_m = reference.mfcc, player.mfcc
    if ref_m.shape[1] < 2 or play_m.shape[1] < 2:
        return None, {"note": "not enough frames to compare timbre"}

    path = dtw_path(ref_m, play_m, metric="cosine", band_rad=config.dtw_band_rad)
    if path.size == 0:
        return None, {"note": "timbre alignment failed"}

    a = ref_m[:, path[:, 0]]
    b = play_m[:, path[:, 1]]
    denom = np.linalg.norm(a, axis=0) * np.linalg.norm(b, axis=0)
    valid = denom > _EPS
    if not np.any(valid):
        return None, {"note": "degenerate MFCC frames"}

    similarity = float(np.mean(np.sum(a * b, axis=0)[valid] / denom[valid]))
    span = config.mfcc_cosine_ceiling - config.mfcc_cosine_floor
    fraction = float(
        np.clip((similarity - config.mfcc_cosine_floor) / span, 0.0, 1.0)
    )
    return fraction, {"mean_cosine_similarity": similarity}


def score_tone(
    reference: LineFeatures,
    player: LineFeatures,
    config: ScoringConfig = DEFAULT_CONFIG,
) -> tuple[float, dict[str, Any]]:
    """Mean of the pitch and timbre sub-scores (spec §5.2).

    When the reference line is mostly unvoiced -- common in percussive rap --
    the pitch sub-score is progressively down-weighted rather than dropped
    outright, and timbre carries the component.
    """
    pitch_fraction, pitch_detail = score_pitch(reference, player, config)
    timbre_fraction, timbre_detail = score_timbre(reference, player, config)

    voiced_fraction = reference.voiced_fraction
    pitch_weight = float(
        np.clip(voiced_fraction / max(config.pitch_min_voiced_fraction, _EPS), 0.0, 1.0)
    )
    if pitch_fraction is None:
        pitch_weight = 0.0

    detail: dict[str, Any] = {
        "pitch": pitch_detail | {"fraction": pitch_fraction, "weight": pitch_weight},
        "timbre": timbre_detail | {"fraction": timbre_fraction, "weight": 1.0},
        "reference_voiced_fraction": voiced_fraction,
    }

    if timbre_fraction is None and pitch_fraction is None:
        return 0.0, detail | {"note": "no comparable tone features"}
    if timbre_fraction is None:
        return float(pitch_fraction), detail
    if pitch_weight <= 0.0:
        return float(timbre_fraction), detail

    total_weight = pitch_weight + 1.0
    fraction = (pitch_weight * float(pitch_fraction) + float(timbre_fraction)) / total_weight
    return float(fraction), detail


# ---------------------------------------------------------------------------
# Loudness (spec §5.3)
# ---------------------------------------------------------------------------


def score_loudness(
    reference: LineFeatures,
    player: LineFeatures,
    matches: list[OnsetMatch],
    config: ScoringConfig = DEFAULT_CONFIG,
) -> tuple[float, dict[str, Any]]:
    """Dynamics-envelope correlation after warping the player onto the
    reference timeline using the timing alignment (spec §5.3).

    Both envelopes come from peak-normalized audio, so this measures *where*
    the player pushes and backs off, not how loud their mic is.
    """
    ref_rms, play_rms = reference.rms, player.rms
    if ref_rms.size < 2 or play_rms.size < 2:
        return 0.0, {"note": "not enough frames to compare loudness"}

    ref_times = reference.frame_times()
    play_times = player.frame_times()

    time_map = build_time_map(matches, reference.onsets, player.onsets)
    if time_map is not None:
        warped = np.interp(time_map(ref_times), play_times, play_rms)
        method = "onset-warped"
    else:
        # No matched onsets to build a warp from; fall back to aligning the
        # envelopes directly so a shifted-but-shaped take still gets credit.
        path = dtw_path(
            ref_rms[None, :], play_rms[None, :], metric="euclidean",
            band_rad=config.dtw_band_rad,
        )
        if path.size == 0:
            return 0.0, {"note": "loudness alignment failed"}
        ref_rms = ref_rms[path[:, 0]]
        warped = play_rms[path[:, 1]]
        method = "envelope-dtw"

    ref_var = float(np.std(ref_rms))
    play_var = float(np.std(warped))
    if ref_var < _EPS or play_var < _EPS:
        # A perfectly flat envelope on either side carries no dynamics
        # information; correlation is undefined.
        return 0.0, {"note": "flat loudness envelope", "method": method}

    correlation = float(
        np.corrcoef(ref_rms, warped)[0, 1]
    )
    if not np.isfinite(correlation):
        return 0.0, {"note": "undefined correlation", "method": method}

    return max(0.0, correlation), {"correlation": correlation, "method": method}


# ---------------------------------------------------------------------------
# Line and verse scoring (spec §5.4)
# ---------------------------------------------------------------------------


def _zero_line(reason: str, config: ScoringConfig, **extra: Any) -> LineScore:
    return LineScore(
        total=0.0,
        timing=0.0,
        tone=0.0,
        loudness=0.0,
        label=label_for_score(0.0),
        detail={"reason": reason, **extra},
    )


def score_line(
    player_chunk: np.ndarray | LineFeatures,
    reference_features: LineFeatures,
    sr: int | None = None,
    config: ScoringConfig = DEFAULT_CONFIG,
) -> LineScore:
    """Score one line of the player's performance against the artist's.

    `player_chunk` is either raw audio (in which case `sr` is required) or
    already-extracted `LineFeatures`. `reference_features` is the cached
    analysis of the artist's vocal stem for the same line.
    """
    if isinstance(player_chunk, LineFeatures):
        player = player_chunk
    else:
        if sr is None:
            raise ValueError("sr is required when passing raw audio")
        player = extract_features(player_chunk, sr, config)

    reference_features.assert_compatible(player)

    # Spec §5.1 / §8.4: a silent attempt scores zero outright. Running the
    # aligners on noise would let DTW "find" a match that isn't there.
    if player.is_silent:
        return _zero_line("silent", config)
    if reference_features.is_silent:
        return _zero_line("reference line is silent", config)

    timing_fraction, matches, timing_detail = score_timing(
        reference_features, player, config
    )
    tone_fraction, tone_detail = score_tone(reference_features, player, config)
    loudness_fraction, loudness_detail = score_loudness(
        reference_features, player, matches, config
    )

    timing = timing_fraction * config.weight_timing
    tone = tone_fraction * config.weight_tone
    loudness = loudness_fraction * config.weight_loudness
    total = timing + tone + loudness

    return LineScore(
        total=float(total),
        timing=float(timing),
        tone=float(tone),
        loudness=float(loudness),
        label=label_for_score(total),
        detail={
            "timing": timing_detail | {"fraction": timing_fraction},
            "tone": tone_detail | {"fraction": tone_fraction},
            "loudness": loudness_detail | {"fraction": loudness_fraction},
            "player_duration": player.duration,
            "reference_duration": reference_features.duration,
        },
    )


def apply_verse_curve(raw: float, config: ScoringConfig = DEFAULT_CONFIG) -> float:
    """Gentle fairness curve on the verse score (spec §5.4)."""
    raw = float(np.clip(raw, 0.0, 100.0))
    return 100.0 * (raw / 100.0) ** config.verse_curve_exponent


def score_verse(
    line_scores: Sequence[LineScore],
    durations: Iterable[float] | None = None,
    config: ScoringConfig = DEFAULT_CONFIG,
) -> VerseScore:
    """Duration-weighted aggregate over a verse (spec §5.4).

    `durations` defaults to each line's reference duration, so longer lines
    count for more. Lines with zero or missing duration fall back to equal
    weight.
    """
    lines = tuple(line_scores)
    if not lines:
        return VerseScore(0.0, 0.0, (), 0.0, 0.0, 0.0)

    if durations is None:
        weights = np.array(
            [float(ls.detail.get("reference_duration") or 0.0) for ls in lines],
            dtype=np.float64,
        )
    else:
        weights = np.asarray(list(durations), dtype=np.float64)

    if weights.size != len(lines):
        raise ValueError("durations length must match line_scores length")
    if not np.all(np.isfinite(weights)) or float(np.sum(weights)) <= 0.0:
        weights = np.ones(len(lines), dtype=np.float64)

    weights = weights / float(np.sum(weights))

    raw = float(np.dot(weights, [ls.total for ls in lines]))
    return VerseScore(
        total=apply_verse_curve(raw, config),
        raw=raw,
        lines=lines,
        timing=float(np.dot(weights, [ls.timing for ls in lines])),
        tone=float(np.dot(weights, [ls.tone for ls in lines])),
        loudness=float(np.dot(weights, [ls.loudness for ls in lines])),
    )
