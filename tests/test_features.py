"""Feature extraction and preprocessing."""

from __future__ import annotations

import numpy as np
import pytest

from canyourap import ScoringConfig, extract_features, is_silent, preprocess
from canyourap.features import hz_to_semitones, peak_normalize, to_mono
from canyourap.types import LineFeatures

from . import synth


def test_all_frame_features_share_one_time_grid(reference_features):
    """Pitch, MFCC and RMS must be indexable by the same frame number."""
    n = reference_features.n_frames
    assert reference_features.pitch_semitones.size == n
    assert reference_features.mfcc.shape[1] == n
    assert reference_features.rms.size == n


def test_frame_times_span_the_line(reference_features):
    times = reference_features.frame_times()
    assert times[0] == 0.0
    assert times[-1] == pytest.approx(reference_features.duration, abs=0.05)


def test_onsets_are_sorted_and_within_the_line(reference_features):
    onsets = reference_features.onsets
    assert onsets.size > 0
    assert np.all(np.diff(onsets) > 0)
    assert onsets.min() >= 0.0
    assert onsets.max() <= reference_features.duration


def test_detected_onsets_track_the_true_syllable_starts(syllables, reference_features):
    """Every synthesised syllable should produce a detected onset near it."""
    true_starts = np.array([s.start for s in syllables])
    detected = reference_features.onsets

    nearest = np.min(np.abs(detected[None, :] - true_starts[:, None]), axis=1)
    assert np.all(nearest < 0.05)


def test_extraction_is_resampling_invariant(syllables, config):
    """Capture is 44.1 kHz (spec §4); analysis is not. The two must agree."""
    at_44k = synth.render(syllables, sr=44100, seed=11)
    at_22k = synth.render(syllables, sr=22050, seed=11)

    f44 = extract_features(at_44k, 44100, config)
    f22 = extract_features(at_22k, 22050, config)

    assert f44.sr == f22.sr == config.analysis_sr
    assert abs(f44.n_frames - f22.n_frames) <= 1
    assert abs(f44.onsets.size - f22.onsets.size) <= 2


def test_stereo_input_is_mixed_to_mono(reference_audio, sr, config):
    stereo = np.stack([reference_audio, reference_audio])
    assert extract_features(stereo, sr, config).n_frames == pytest.approx(
        extract_features(reference_audio, sr, config).n_frames
    )


def test_to_mono_rejects_3d_input():
    with pytest.raises(ValueError, match="1-D or 2-D"):
        to_mono(np.zeros((2, 2, 2)))


# ---- Silence gate ---------------------------------------------------------


def test_digital_silence_is_silent(sr, config):
    assert is_silent(preprocess(synth.silence(2.0, sr), sr, config), config)


def test_room_tone_is_silent(sr, config):
    assert is_silent(preprocess(synth.quiet_noise(2.0, sr), sr, config), config)


def test_a_real_take_is_not_silent(reference_audio, sr, config):
    assert not is_silent(preprocess(reference_audio, sr, config), config)


def test_a_quiet_but_real_take_is_not_silent(reference_audio, sr, config):
    """Turning the mic down must not be mistaken for saying nothing."""
    assert not is_silent(preprocess(reference_audio * 0.05, sr, config), config)


def test_silent_features_are_flagged_and_empty(sr, config):
    features = extract_features(synth.silence(1.0, sr), sr, config)
    assert features.is_silent
    assert features.onsets.size == 0
    assert features.duration == pytest.approx(1.0, abs=0.01)


# ---- Small helpers --------------------------------------------------------


def test_peak_normalize_scales_to_unity():
    assert np.max(np.abs(peak_normalize(np.array([0.0, 0.25, -0.5])))) == pytest.approx(1.0)


def test_peak_normalize_leaves_all_zeros_alone():
    np.testing.assert_array_equal(peak_normalize(np.zeros(4)), np.zeros(4))


def test_hz_to_semitones_is_anchored_at_a440():
    np.testing.assert_allclose(hz_to_semitones(np.array([440.0])), [0.0], atol=1e-9)
    np.testing.assert_allclose(hz_to_semitones(np.array([880.0])), [12.0], atol=1e-9)


def test_hz_to_semitones_marks_unvoiced_frames():
    out = hz_to_semitones(np.array([0.0, -1.0, np.nan, 440.0]))
    assert np.isnan(out[:3]).all()
    assert out[3] == pytest.approx(0.0)


def test_preprocess_removes_dc_offset(reference_audio, sr, config):
    biased = reference_audio + 0.3
    assert abs(float(np.mean(preprocess(biased, sr, config)))) < 1e-3


def test_preprocess_handles_empty_input(sr, config):
    assert preprocess(np.zeros(0), sr, config).size == 0


def test_voiced_fraction_is_a_proportion(reference_features):
    assert 0.0 < reference_features.voiced_fraction <= 1.0


# ---- Persistence (spec §3.3) ---------------------------------------------


def test_features_survive_an_npz_round_trip(reference_features, tmp_path):
    path = tmp_path / "line_0_features.npz"
    reference_features.save(path)
    loaded = LineFeatures.load(path)

    np.testing.assert_allclose(loaded.onsets, reference_features.onsets)
    np.testing.assert_allclose(loaded.rms, reference_features.rms)
    np.testing.assert_allclose(loaded.mfcc, reference_features.mfcc)
    np.testing.assert_array_equal(
        np.isnan(loaded.pitch_semitones), np.isnan(reference_features.pitch_semitones)
    )
    assert loaded.sr == reference_features.sr
    assert loaded.hop_length == reference_features.hop_length
    assert loaded.duration == pytest.approx(reference_features.duration)
    assert loaded.is_silent == reference_features.is_silent


def test_reloaded_features_still_score_100(reference_features, tmp_path):
    """Cached reference features must score identically to freshly computed ones."""
    from canyourap import score_line

    path = tmp_path / "line.npz"
    reference_features.save(path)

    assert score_line(LineFeatures.load(path), reference_features).total == pytest.approx(
        100.0, abs=1e-6
    )


def test_compatibility_check_rejects_a_different_hop(reference_audio, sr):
    a = extract_features(reference_audio, sr, ScoringConfig())
    b = extract_features(reference_audio, sr, ScoringConfig(hop_length=441))
    with pytest.raises(ValueError, match="feature framing mismatch"):
        a.assert_compatible(b)
