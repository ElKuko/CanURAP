"""Verse aggregation and the fairness curve (spec §5.4)."""

from __future__ import annotations

import pytest

from canyourap import ScoringConfig, apply_verse_curve, label_for_score, score_verse
from canyourap.types import LineScore


def make_line(total: float, duration: float = 1.0) -> LineScore:
    return LineScore(
        total=total,
        timing=total * 0.5,
        tone=total * 0.3,
        loudness=total * 0.2,
        label=label_for_score(total),
        detail={"reference_duration": duration},
    )


def test_curve_fixes_the_endpoints():
    assert apply_verse_curve(0.0) == pytest.approx(0.0)
    assert apply_verse_curve(100.0) == pytest.approx(100.0)


def test_curve_lifts_the_middle():
    """Exponent < 1 should raise mid-range scores, never lower them."""
    for raw in (10.0, 25.0, 50.0, 75.0, 90.0):
        assert apply_verse_curve(raw) > raw


def test_curve_is_monotonic():
    values = [apply_verse_curve(v) for v in range(0, 101, 5)]
    assert values == sorted(values)


def test_curve_clamps_out_of_range_input():
    assert apply_verse_curve(-10.0) == pytest.approx(0.0)
    assert apply_verse_curve(150.0) == pytest.approx(100.0)


def test_exponent_of_one_is_the_identity():
    config = ScoringConfig(verse_curve_exponent=1.0)
    assert apply_verse_curve(42.0, config) == pytest.approx(42.0)


def test_longer_lines_count_for_more():
    """Spec §5.4: duration-weighted mean."""
    lines = [make_line(100.0, duration=3.0), make_line(0.0, duration=1.0)]
    verse = score_verse(lines)

    assert verse.raw == pytest.approx(75.0)
    assert verse.total == pytest.approx(apply_verse_curve(75.0))


def test_durations_default_to_reference_duration():
    lines = [make_line(100.0, duration=3.0), make_line(0.0, duration=1.0)]
    assert score_verse(lines).raw == pytest.approx(
        score_verse(lines, durations=[3.0, 1.0]).raw
    )


def test_explicit_durations_override_line_detail():
    lines = [make_line(100.0, duration=3.0), make_line(0.0, duration=1.0)]
    assert score_verse(lines, durations=[1.0, 1.0]).raw == pytest.approx(50.0)


def test_zero_durations_fall_back_to_equal_weight():
    lines = [make_line(100.0, duration=0.0), make_line(0.0, duration=0.0)]
    assert score_verse(lines).raw == pytest.approx(50.0)


def test_component_breakdown_is_duration_weighted():
    lines = [make_line(100.0, duration=3.0), make_line(0.0, duration=1.0)]
    verse = score_verse(lines)

    assert verse.timing == pytest.approx(37.5)
    assert verse.tone == pytest.approx(22.5)
    assert verse.loudness == pytest.approx(15.0)


def test_empty_verse_scores_zero():
    verse = score_verse([])
    assert verse.total == 0.0
    assert verse.lines == ()


def test_duration_length_mismatch_is_rejected():
    with pytest.raises(ValueError, match="durations length"):
        score_verse([make_line(50.0)], durations=[1.0, 2.0])


def test_verse_is_json_serialisable():
    import json

    json.loads(json.dumps(score_verse([make_line(80.0), make_line(60.0)]).to_dict()))
