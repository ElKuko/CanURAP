"""Config validation, serialisation and feedback tiers (spec §5.5, §8.7)."""

from __future__ import annotations

import pytest

from canyourap import DEFAULT_CONFIG, ScoringConfig, label_for_score


def test_weights_sum_to_100():
    """Spec §5: 50 / 30 / 20."""
    assert DEFAULT_CONFIG.weight_timing == 50.0
    assert DEFAULT_CONFIG.weight_tone == 30.0
    assert DEFAULT_CONFIG.weight_loudness == 20.0
    assert DEFAULT_CONFIG.total_weight == 100.0


def test_hop_is_about_10ms():
    """Spec §3.3 specifies a 10 ms hop."""
    assert DEFAULT_CONFIG.hop_seconds == pytest.approx(0.010, abs=0.0005)


def test_rms_frame_length_matches_the_configured_window():
    config = ScoringConfig(rms_window_ms=50.0)
    assert config.rms_frame_length == pytest.approx(0.050 * config.analysis_sr, abs=1)


def test_rms_frame_length_never_falls_below_the_hop():
    assert ScoringConfig(rms_window_ms=0.1).rms_frame_length == ScoringConfig().hop_length


def test_config_is_immutable():
    with pytest.raises(Exception):
        DEFAULT_CONFIG.weight_timing = 10.0  # type: ignore[misc]


def test_evolve_returns_a_new_config():
    tuned = DEFAULT_CONFIG.evolve(weight_timing=60.0)
    assert tuned.weight_timing == 60.0
    assert DEFAULT_CONFIG.weight_timing == 50.0


def test_dict_round_trip():
    assert ScoringConfig.from_dict(DEFAULT_CONFIG.to_dict()) == DEFAULT_CONFIG


def test_file_round_trip(tmp_path):
    path = tmp_path / "scoring.json"
    tuned = DEFAULT_CONFIG.evolve(verse_curve_exponent=0.9, onset_delta=0.08)
    tuned.save(path)
    assert ScoringConfig.load(path) == tuned


def test_unknown_keys_are_rejected():
    data = DEFAULT_CONFIG.to_dict() | {"swagger": 11}
    with pytest.raises(ValueError, match="unknown config keys"):
        ScoringConfig.from_dict(data)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"analysis_sr": 0}, "analysis_sr"),
        ({"hop_length": -1}, "hop_length"),
        ({"timing_good_score": 1.5}, "timing_good_score"),
        ({"timing_perfect_ms": 500.0}, "timing thresholds"),
        ({"timing_precision_weight": 2.0}, "timing_precision_weight"),
        ({"pitch_fmin_hz": 2000.0}, "pitch_fmin_hz"),
        ({"mfcc_cosine_floor": 0.99}, "mfcc_cosine_floor"),
        ({"dtw_band_rad": 0.0}, "dtw_band_rad"),
    ],
)
def test_invalid_configs_are_rejected(kwargs, message):
    with pytest.raises(ValueError, match=message):
        ScoringConfig(**kwargs)


@pytest.mark.parametrize(
    ("score", "label"),
    [
        (100.0, "Perfect"),
        (90.0, "Perfect"),
        (89.9, "Great"),
        (75.0, "Great"),
        (74.9, "Good"),
        (55.0, "Good"),
        (54.9, "Off-beat"),
        (30.0, "Off-beat"),
        (29.9, "Missed"),
        (0.0, "Missed"),
    ],
)
def test_feedback_tier_boundaries(score, label):
    """Spec §5.5."""
    assert label_for_score(score) == label
