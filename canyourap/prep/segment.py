"""Line boundary derivation from the vocal stem (spec §3.2).

The scorer only ever sees one line at a time, so prep's job is to turn a whole
vocal stem plus a lyric sheet into per-line `[start_ms, end_ms)` windows.

Boundaries come from one of three backends, in descending order of trust:

* ``lrc``    -- start times from synced lyrics, ends trimmed to vocal energy.
* ``bounds`` -- hand-authored windows, for manual prep (spec §7).
* ``energy`` -- vocal-activity regions paired with lyric lines in order. No
  extra dependencies, but it is guessing: it knows where singing happens, not
  which words they are. Always inspect its output before trusting a song.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..config import DEFAULT_CONFIG, ScoringConfig


@dataclass(frozen=True)
class Region:
    """A span of vocal activity, in seconds."""

    start: float
    end: float

    @property
    def duration(self) -> float:
        return self.end - self.start


def frame_rms(y: np.ndarray, config: ScoringConfig = DEFAULT_CONFIG) -> np.ndarray:
    """RMS envelope of a whole stem, on the config's frame grid.

    Deliberately *not* normalized: the absolute level is what distinguishes a
    quiet passage from a stem that is silent end to end.
    """
    import librosa

    if y.size == 0:
        return np.zeros(0, dtype=np.float64)

    rms = librosa.feature.rms(
        y=np.ascontiguousarray(y, dtype=np.float64),
        frame_length=config.rms_frame_length,
        hop_length=config.hop_length,
    )
    return np.asarray(rms[0], dtype=np.float64)


def activity_level(
    rms: np.ndarray, threshold_db: float = -40.0, config: ScoringConfig = DEFAULT_CONFIG
) -> float:
    """The RMS value at which a frame counts as singing.

    Two guards, because either alone fails:

    * relative to the stem's loudest frame, so the threshold follows however hot
      the stem was mastered;
    * an absolute floor from the silence gate, so a stem containing nothing but
      room tone does not have its own noise promoted to "vocal" by the relative
      test (spec §8.4).
    """
    if rms.size == 0:
        return float("inf")
    reference = float(np.max(rms))
    return max(reference * 10.0 ** (threshold_db / 20.0), config.silence_rms_threshold)


def activity_mask(rms: np.ndarray, level: float, release_db: float = -6.0) -> np.ndarray:
    """Schmitt-triggered voice-activity mask over an RMS envelope.

    A single threshold chatters on and off through the decay of every syllable,
    fragmenting one line into a dozen regions. The hysteresis (open at `level`,
    stay open until `release_db` below it) holds a line together through its
    internal dips.
    """
    if rms.size == 0:
        return np.zeros(0, dtype=bool)

    close_level = level * 10.0 ** (release_db / 20.0)

    mask = np.zeros(rms.shape, dtype=bool)
    active = False
    for i, value in enumerate(rms):
        active = value >= close_level if active else value >= level
        mask[i] = active
    return mask


def mask_to_regions(
    mask: np.ndarray,
    hop_seconds: float,
    min_active_ms: float = 200.0,
    min_gap_ms: float = 300.0,
) -> list[Region]:
    """Convert a boolean mask into regions, bridging short gaps.

    Gaps shorter than `min_gap_ms` are breaths inside a line, not line breaks,
    so they are filled before regions shorter than `min_active_ms` are dropped
    as clicks or bleed.
    """
    if mask.size == 0 or not mask.any():
        return []

    # Indices where the mask flips, padded so the first/last runs are closed.
    padded = np.concatenate(([False], mask, [False]))
    flips = np.flatnonzero(padded[1:] != padded[:-1])
    spans: list[list[int]] = [
        [int(start), int(end)] for start, end in zip(flips[0::2], flips[1::2])
    ]

    min_gap_frames = min_gap_ms / 1000.0 / hop_seconds
    merged: list[list[int]] = [spans[0]]
    for span in spans[1:]:
        if span[0] - merged[-1][1] < min_gap_frames:
            merged[-1][1] = span[1]
        else:
            merged.append(span)

    min_active_frames = min_active_ms / 1000.0 / hop_seconds
    return [
        Region(start=span[0] * hop_seconds, end=span[1] * hop_seconds)
        for span in merged
        if (span[1] - span[0]) >= min_active_frames
    ]


def detect_regions(
    y: np.ndarray,
    config: ScoringConfig = DEFAULT_CONFIG,
    threshold_db: float = -40.0,
    min_active_ms: float = 200.0,
    min_gap_ms: float = 300.0,
) -> list[Region]:
    """Vocal-activity regions across a whole stem."""
    rms = frame_rms(y, config)
    level = activity_level(rms, threshold_db, config)
    return mask_to_regions(
        activity_mask(rms, level),
        config.hop_seconds,
        min_active_ms=min_active_ms,
        min_gap_ms=min_gap_ms,
    )


def _split_longest(regions: list[Region], rms: np.ndarray, hop_seconds: float) -> list[Region]:
    """Split the longest region at its quietest interior frame."""
    index = max(range(len(regions)), key=lambda i: regions[i].duration)
    target = regions[index]

    lo = int(round(target.start / hop_seconds))
    hi = min(int(round(target.end / hop_seconds)), rms.size)
    # Keep the split away from the edges so we never emit a zero-length region.
    margin = max(1, int(round(0.15 / hop_seconds)))
    if hi - lo <= 2 * margin:
        return regions

    interior = rms[lo + margin : hi - margin]
    cut = (lo + margin + int(np.argmin(interior))) * hop_seconds

    return (
        regions[:index]
        + [Region(target.start, cut), Region(cut, target.end)]
        + regions[index + 1 :]
    )


def _merge_closest(regions: list[Region]) -> list[Region]:
    """Merge the adjacent pair separated by the smallest gap."""
    gaps = [regions[i + 1].start - regions[i].end for i in range(len(regions) - 1)]
    index = int(np.argmin(gaps))
    merged = Region(regions[index].start, regions[index + 1].end)
    return regions[:index] + [merged] + regions[index + 2 :]


def fit_regions_to_count(
    regions: list[Region], n_lines: int, rms: np.ndarray, hop_seconds: float
) -> list[Region]:
    """Coerce detected regions to exactly `n_lines` by merging/splitting.

    This is the guessing step: energy tells us *that* someone sang, never
    *which line* it was. Merging the smallest gaps and splitting at the
    quietest interior frames is the best available heuristic, and it is still a
    heuristic.
    """
    if n_lines <= 0:
        raise ValueError("n_lines must be positive")
    if not regions:
        raise ValueError("no vocal activity detected in the stem")

    regions = list(regions)
    while len(regions) > n_lines:
        regions = _merge_closest(regions)
    while len(regions) < n_lines:
        before = len(regions)
        regions = _split_longest(regions, rms, hop_seconds)
        if len(regions) == before:  # nothing left splittable
            break
    return regions


def refine_end(
    rms: np.ndarray,
    hop_seconds: float,
    start: float,
    hard_end: float,
    level: float,
    min_duration: float = 0.30,
    tail_ms: float = 120.0,
) -> float:
    """Trim a line's end back to where the singing actually stops.

    With LRC input, a line nominally runs until the next line starts, which in
    a sparse verse can be seconds of silence. Reference features extracted over
    that silence would drag the loudness envelope and dilute the comparison, so
    the end is pulled back to the last active frame plus a short tail.
    """
    lo = max(0, int(round(start / hop_seconds)))
    hi = min(int(round(hard_end / hop_seconds)), rms.size)
    if hi <= lo:
        return hard_end

    active = np.flatnonzero(rms[lo:hi] >= level)
    if active.size == 0:
        return hard_end

    end = start + (int(active[-1]) + 1) * hop_seconds + tail_ms / 1000.0
    return float(min(hard_end, max(end, start + min_duration)))


def bounds_from_starts(
    starts_ms: list[int],
    stem_duration_ms: int,
    rms: np.ndarray,
    hop_seconds: float,
    level: float,
    trim_ends: bool = True,
) -> list[tuple[int, int]]:
    """Turn per-line start times into `[start_ms, end_ms)` pairs.

    Each line runs until the next one begins (the last until the stem ends),
    then the end is trimmed back to real vocal energy.
    """
    if not starts_ms:
        return []
    if any(b < a for a, b in zip(starts_ms, starts_ms[1:])):
        raise ValueError("line start times must be non-decreasing")

    bounds: list[tuple[int, int]] = []
    for i, raw_start in enumerate(starts_ms):
        # A timestamp past the end of the stem is bad input; clamp rather than
        # emit an inverted window, and let the caller's validation flag it.
        start = max(0, min(int(raw_start), stem_duration_ms))
        hard_end = starts_ms[i + 1] if i + 1 < len(starts_ms) else stem_duration_ms
        hard_end = max(start, min(int(hard_end), stem_duration_ms))

        if hard_end <= start:
            bounds.append((start, start))
            continue

        end = hard_end / 1000.0
        if trim_ends:
            end = refine_end(rms, hop_seconds, start / 1000.0, hard_end / 1000.0, level)
        bounds.append((start, max(start, int(round(end * 1000.0)))))
    return bounds
