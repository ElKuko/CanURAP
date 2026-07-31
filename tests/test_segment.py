"""Line boundary derivation from a vocal stem (spec §3.2)."""

from __future__ import annotations

import numpy as np
import pytest

from canyourap.prep.segment import (
    activity_level,
    activity_mask,
    bounds_from_starts,
    detect_regions,
    fit_regions_to_count,
    frame_rms,
    mask_to_regions,
    refine_end,
)

from . import synth

SR = 22050
TOLERANCE_S = 0.10


@pytest.fixture(scope="module")
def song():
    return synth.synth_song(n_lines=4, sr=SR)


@pytest.fixture(scope="module")
def stem_rms(song, config):
    return frame_rms(song[0], config)


@pytest.fixture(scope="module")
def stem_level(stem_rms, config):
    return activity_level(stem_rms, config=config)


def test_detects_one_region_per_line(song, config):
    audio, lines = song
    regions = detect_regions(audio, config)
    assert len(regions) == len(lines)


def test_region_boundaries_track_the_truth(song, config):
    audio, lines = song
    regions = detect_regions(audio, config)
    for region, line in zip(regions, lines):
        assert region.start == pytest.approx(line.start, abs=TOLERANCE_S)
        assert region.end == pytest.approx(line.end, abs=TOLERANCE_S)


def test_silence_yields_no_regions(config):
    regions = detect_regions(synth.silence(3.0, sr=SR), config)
    assert regions == []


def test_room_tone_yields_no_regions(config):
    """A stem that is only noise floor must not look like singing."""
    regions = detect_regions(synth.quiet_noise(3.0, sr=SR), config)
    assert regions == []


def test_hysteresis_holds_a_line_together():
    """A dip below the open threshold must not split one line in two.

    With a single threshold this envelope produces two regions; the release
    threshold keeps it as one.
    """
    rms = np.array([0.001, 0.5, 0.5, 0.02, 0.5, 0.5, 0.001], dtype=np.float64)
    mask = activity_mask(rms, level=0.05, release_db=-20.0)
    assert mask.tolist() == [False, True, True, True, True, True, False]

    strict = activity_mask(rms, level=0.05, release_db=0.0)
    assert strict.tolist() == [False, True, True, False, True, True, False]


def test_short_gaps_are_bridged():
    """Breaths inside a line are not line breaks."""
    mask = np.array([True] * 30 + [False] * 5 + [True] * 30, dtype=bool)
    regions = mask_to_regions(mask, hop_seconds=0.01, min_gap_ms=300.0)
    assert len(regions) == 1


def test_long_gaps_separate_lines():
    mask = np.array([True] * 30 + [False] * 60 + [True] * 30, dtype=bool)
    regions = mask_to_regions(mask, hop_seconds=0.01, min_gap_ms=300.0)
    assert len(regions) == 2


def test_blips_shorter_than_min_active_are_dropped():
    mask = np.array([True] * 3 + [False] * 60 + [True] * 40, dtype=bool)
    regions = mask_to_regions(mask, hop_seconds=0.01, min_active_ms=200.0)
    assert len(regions) == 1


def test_fit_merges_when_too_many_regions(song, config, stem_rms):
    audio, lines = song
    regions = detect_regions(audio, config)
    fitted = fit_regions_to_count(regions, 2, stem_rms, config.hop_seconds)
    assert len(fitted) == 2
    # Merging preserves the outer extent of the performance.
    assert fitted[0].start == pytest.approx(regions[0].start)
    assert fitted[-1].end == pytest.approx(regions[-1].end)


def test_fit_splits_when_too_few_regions(song, config, stem_rms):
    audio, _ = song
    regions = detect_regions(audio, config)
    fitted = fit_regions_to_count(regions, 6, stem_rms, config.hop_seconds)
    assert len(fitted) == 6
    assert all(region.duration > 0 for region in fitted)


def test_fit_rejects_empty_input(stem_rms, config):
    with pytest.raises(ValueError, match="no vocal activity"):
        fit_regions_to_count([], 3, stem_rms, config.hop_seconds)


def test_refine_end_trims_trailing_silence(song, config, stem_rms, stem_level):
    """An LRC line runs to the next timestamp; the singing stops earlier."""
    _, lines = song
    first, second = lines[0], lines[1]
    trimmed = refine_end(
        stem_rms, config.hop_seconds, first.start, second.start, stem_level
    )
    assert trimmed < second.start
    assert trimmed == pytest.approx(first.end, abs=0.2)


def test_refine_end_keeps_hard_end_when_nothing_is_active(config):
    quiet = frame_rms(synth.quiet_noise(2.0, sr=SR), config)
    level = activity_level(quiet, config=config)
    assert refine_end(quiet, config.hop_seconds, 0.0, 2.0, level) == 2.0


def test_bounds_from_starts_chains_lines(song, config, stem_rms, stem_level):
    audio, lines = song
    duration_ms = int(audio.size / SR * 1000)
    starts = [int(line.start * 1000) for line in lines]

    bounds = bounds_from_starts(
        starts, duration_ms, stem_rms, config.hop_seconds, stem_level, trim_ends=False
    )
    assert [b[0] for b in bounds] == starts
    # Untrimmed, each line runs right up to the next.
    assert [b[1] for b in bounds[:-1]] == starts[1:]
    assert bounds[-1][1] == duration_ms


def test_bounds_from_starts_trims_to_real_energy(song, config, stem_rms, stem_level):
    audio, lines = song
    duration_ms = int(audio.size / SR * 1000)
    starts = [int(line.start * 1000) for line in lines]

    bounds = bounds_from_starts(
        starts, duration_ms, stem_rms, config.hop_seconds, stem_level
    )
    for (_, end_ms), line in zip(bounds, lines):
        assert end_ms / 1000.0 == pytest.approx(line.end, abs=0.25)


def test_bounds_from_starts_rejects_unsorted_input(stem_rms, config, stem_level):
    with pytest.raises(ValueError, match="non-decreasing"):
        bounds_from_starts(
            [5000, 1000], 10_000, stem_rms, config.hop_seconds, stem_level
        )


def test_bounds_are_clamped_to_the_stem(stem_rms, config, stem_level):
    """A timestamp past the end of the audio must not produce a bogus window."""
    bounds = bounds_from_starts(
        [1000, 99_000], 5_000, stem_rms, config.hop_seconds, stem_level
    )
    assert all(end <= 5_000 for _, end in bounds)
    assert all(end >= start for start, end in bounds)
