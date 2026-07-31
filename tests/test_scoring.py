"""Scoring behaviour, led by the three correctness tests from spec §9."""

from __future__ import annotations

import numpy as np
import pytest

from canyourap import ScoringConfig, extract_features, score_line
from canyourap.alignment import estimate_global_offset
from canyourap.scoring import onset_score_curve

from . import synth


# ---------------------------------------------------------------------------
# Spec §9: "These three tests define correctness."
# ---------------------------------------------------------------------------


def test_artist_stem_against_itself_scores_100(reference_audio, reference_features, sr):
    """Feeding the artist's own vocal stem back in must score ~100."""
    score = score_line(reference_audio, reference_features, sr=sr)

    assert score.total == pytest.approx(100.0, abs=1e-6)
    assert score.timing == pytest.approx(50.0, abs=1e-6)
    assert score.tone == pytest.approx(30.0, abs=1e-6)
    assert score.loudness == pytest.approx(20.0, abs=1e-6)
    assert score.label == "Perfect"


def test_silence_scores_0(reference_features, sr):
    """Feeding silence must score 0 (spec §5.1, §8.4)."""
    duration = reference_features.duration
    score = score_line(synth.silence(duration, sr), reference_features, sr=sr)

    assert score.total == 0.0
    assert (score.timing, score.tone, score.loudness) == (0.0, 0.0, 0.0)
    assert score.label == "Missed"
    assert score.detail["reason"] == "silent"


def test_room_tone_scores_0(reference_features, sr):
    """A mic that is on but idle is still 'no attempt' -- DTW must not find a
    match in noise (spec §8.4)."""
    duration = reference_features.duration
    score = score_line(synth.quiet_noise(duration, sr), reference_features, sr=sr)

    assert score.total == 0.0
    assert score.detail["reason"] == "silent"


def test_stem_shifted_200ms_loses_timing_but_keeps_tone_and_loudness(
    reference_audio, reference_features, sr
):
    """Spec §9: +200 ms should lose most timing points, keep tone/loudness high."""
    late = synth.shift(reference_audio, sr, 0.200)
    score = score_line(late, reference_features, sr=sr)

    # 200 ms sits in the 150-300 ms falloff: 0.4 -> 0.0, so ~0.27 of 50.
    assert score.timing < 0.40 * 50.0
    assert score.tone > 0.90 * 30.0
    assert score.loudness > 0.90 * 20.0


# ---------------------------------------------------------------------------
# Timing curve and alignment
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("deviation_ms", "expected"),
    [
        (0.0, 1.0),
        (25.0, 1.0),
        (50.0, 1.0),  # boundary: still perfect
        (100.0, 0.7),  # midpoint of the 1.0 -> 0.4 falloff
        (150.0, 0.4),  # boundary
        (225.0, 0.2),  # midpoint of the 0.4 -> 0.0 falloff
        (300.0, 0.0),  # boundary
        (400.0, 0.0),
        (5000.0, 0.0),
    ],
)
def test_onset_score_curve_breakpoints(deviation_ms, expected):
    assert float(onset_score_curve(deviation_ms / 1000.0)) == pytest.approx(expected)


def test_onset_score_curve_is_symmetric():
    assert float(onset_score_curve(-0.12)) == float(onset_score_curve(0.12))


def test_onset_score_curve_is_vectorised():
    out = onset_score_curve(np.array([0.0, 0.150, 0.400]))
    assert out.shape == (3,)
    np.testing.assert_allclose(out, [1.0, 0.4, 0.0])


def test_shift_within_50ms_is_still_perfect_timing(
    reference_audio, reference_features, sr
):
    early = synth.shift(reference_audio, sr, 0.040)
    assert score_line(early, reference_features, sr=sr).timing == pytest.approx(
        50.0, abs=1e-6
    )


def test_timing_degrades_monotonically_with_lateness(
    reference_audio, reference_features, sr
):
    timings = [
        score_line(
            synth.shift(reference_audio, sr, ms / 1000.0), reference_features, sr=sr
        ).timing
        for ms in (0, 100, 200, 300)
    ]
    assert timings == sorted(timings, reverse=True)
    assert timings[0] > timings[-1]


@pytest.mark.parametrize("shift_ms", [-150, -80, 100, 200])
def test_global_offset_is_recovered(
    reference_audio, reference_features, sr, shift_ms
):
    """The scorer should report *how* late or early the take was."""
    shifted = synth.shift(reference_audio, sr, shift_ms / 1000.0)
    score = score_line(shifted, reference_features, sr=sr)

    assert score.detail["timing"]["global_offset_ms"] == pytest.approx(
        shift_ms, abs=25.0
    )


def test_uniformly_late_take_is_not_reindexed_onto_neighbouring_syllables(
    reference_audio, reference_features, sr
):
    """Regression: a take that is uniformly late must be scored as late.

    Without a global-offset stage, the per-onset matcher slides the whole
    correspondence by one syllable, reporting "missed the first onset, nailed
    everything else" and handing back near-full timing marks for a performance
    that was 200 ms behind from start to finish.
    """
    late = synth.shift(reference_audio, sr, 0.200)
    detail = score_line(late, reference_features, sr=sr).detail["timing"]

    # Nearly every onset should still be *matched* ...
    assert detail["n_missed"] <= 1
    assert detail["n_matched"] >= detail["n_reference_onsets"] - 1
    # ... but matched late, not on time.
    assert detail["mean_abs_deviation_ms"] == pytest.approx(200.0, abs=30.0)
    assert detail["fraction"] < 0.40


def test_estimate_global_offset_prefers_the_smallest_shift():
    """On an ambiguous metronomic grid, ties resolve toward no shift."""
    ref = np.arange(8) * 0.25
    offset = estimate_global_offset(
        ref, ref.copy(), max_offset=0.4, score_fn=onset_score_curve
    )
    assert offset == pytest.approx(0.0, abs=1e-9)


def test_estimate_global_offset_handles_empty_sequences():
    empty = np.zeros(0)
    assert estimate_global_offset(
        empty, np.array([1.0]), 0.4, onset_score_curve
    ) == 0.0
    assert estimate_global_offset(
        np.array([1.0]), empty, 0.4, onset_score_curve
    ) == 0.0


# ---------------------------------------------------------------------------
# Invariances the spec calls out explicitly (§8.2, §8.3)
# ---------------------------------------------------------------------------


def test_scoring_is_invariant_to_mic_gain(reference_audio, reference_features, sr):
    """Spec §8.3: mic gain and distance must not move the score."""
    loud = score_line(np.clip(reference_audio * 4.0, -1.0, 1.0), reference_features, sr=sr)
    quiet = score_line(reference_audio * 0.05, reference_features, sr=sr)

    assert quiet.total == pytest.approx(100.0, abs=1e-6)
    # Clipping at 4x is real distortion, so allow a little more slack there.
    assert loud.total > 95.0


@pytest.mark.parametrize("semitones", [-5, 5, 7, 12])
def test_pitch_score_is_invariant_to_vocal_register(
    syllables, reference_features, sr, semitones
):
    """Spec §5.2a / §8.2: never compare absolute pitch.

    A player whose voice sits in a different register sings the same *contour*;
    after median normalisation the pitch sub-score must be unaffected. (Timbre
    legitimately does change with register, so only the pitch sub-score is
    asserted here.)
    """
    transposed = synth.render(synth.transpose(syllables, semitones), sr=sr, seed=11)
    detail = score_line(transposed, reference_features, sr=sr).detail

    assert detail["tone"]["pitch"]["fraction"] == pytest.approx(1.0, abs=0.05)


# ---------------------------------------------------------------------------
# Discrimination
# ---------------------------------------------------------------------------


def test_dropping_most_syllables_loses_timing(reference_features, sr):
    sparse = synth.render(synth.default_syllables(n=4, seed=7), sr=sr, seed=11)
    score = score_line(sparse, reference_features, sr=sr)

    assert score.timing < 0.35 * 50.0
    assert score.total < 60.0


def test_extra_syllables_are_free_under_the_spec_formula(
    syllables, reference_features, sr
):
    """Documents a real hole in spec §5.1 step 4.

    Timing averages over *reference* onsets only, so it measures recall. A
    player who doubles up on syllables still hits every reference onset and
    keeps full timing marks. See `timing_precision_weight`.
    """
    spam = synth.render(synth.add_extra_syllables(syllables), sr=sr, seed=11)
    score = score_line(spam, reference_features, sr=sr)

    assert score.timing > 0.90 * 50.0
    assert score.detail["timing"]["precision"] < 0.75


def test_timing_precision_weight_penalises_syllable_spam(
    syllables, reference_features, sr
):
    """The opt-in fix for the hole above."""
    spam = synth.render(synth.add_extra_syllables(syllables), sr=sr, seed=11)
    strict = ScoringConfig(timing_precision_weight=1.0)

    spec_timing = score_line(spam, reference_features, sr=sr).timing
    strict_timing = score_line(spam, reference_features, sr=sr, config=strict).timing

    assert strict_timing < spec_timing


def test_precision_weight_does_not_break_the_identity_invariant(
    reference_audio, reference_features, sr
):
    strict = ScoringConfig(timing_precision_weight=1.0)
    score = score_line(reference_audio, reference_features, sr=sr, config=strict)
    assert score.total == pytest.approx(100.0, abs=1e-6)


# ---------------------------------------------------------------------------
# API surface
# ---------------------------------------------------------------------------


def test_score_line_accepts_precomputed_features(reference_features):
    """The realtime path re-uses already-extracted player features."""
    score = score_line(reference_features, reference_features)
    assert score.total == pytest.approx(100.0, abs=1e-6)


def test_score_line_requires_sr_for_raw_audio(reference_audio, reference_features):
    with pytest.raises(ValueError, match="sr is required"):
        score_line(reference_audio, reference_features)


def test_mismatched_analysis_framing_is_rejected(reference_audio, reference_features, sr):
    """Reference features must be re-extracted when the analysis config changes."""
    other = extract_features(reference_audio, sr, ScoringConfig(hop_length=441))
    with pytest.raises(ValueError, match="feature framing mismatch"):
        score_line(other, reference_features)


def test_score_detail_is_json_serialisable(reference_audio, reference_features, sr):
    import json

    score = score_line(reference_audio, reference_features, sr=sr)
    json.loads(json.dumps(score.to_dict()))
