"""Alignment primitives shared by the scoring components.

Two different problems, two different algorithms:

* Onsets are sparse event sequences where both misses and extra hits are
  meaningful, so they get an edit-distance style DP that can skip on either
  side (`align_onsets`). A plain DTW cannot express "the player never rapped
  that syllable".
* Pitch and MFCC contours are dense frame sequences, so they get classic DTW
  with a Sakoe-Chiba band (`dtw_path`).
"""

from __future__ import annotations

from typing import Callable, NamedTuple

import numpy as np

_SKIP_REF_COST = 1.0  # an unmatched reference onset scores 0 (spec §5.1)
_SKIP_PLAYER_COST = 0.25  # extra player onsets aren't scored, but shouldn't be free

_OP_MATCH = 0
_OP_SKIP_REF = 1
_OP_SKIP_PLAYER = 2


class OnsetMatch(NamedTuple):
    ref_index: int
    player_index: int | None  # None => the player missed this onset
    deviation: float  # seconds, signed (player - reference); inf when missed


def estimate_global_offset(
    ref_onsets: np.ndarray,
    player_onsets: np.ndarray,
    max_offset: float,
    score_fn: Callable[[np.ndarray], np.ndarray],
) -> float:
    """Best single time offset (seconds) explaining the player's onsets.

    Positive means the player is behind the artist. This exists to disambiguate
    correspondence, not to forgive lateness: a take that is uniformly late looks
    locally identical to an on-time take that dropped its first syllable, and
    the per-onset matcher will happily choose the flattering reading. Pinning a
    single global offset first makes the honest reading the cheap one, and the
    offset is then *added back* before scoring so the player is still charged
    for being late.

    Candidates are the pairwise onset differences within `max_offset`, rounded
    to 1 ms (which also bounds the search). Ties prefer the smallest shift.
    """
    ref_onsets = np.asarray(ref_onsets, dtype=np.float64).ravel()
    player_onsets = np.asarray(player_onsets, dtype=np.float64).ravel()
    if ref_onsets.size == 0 or player_onsets.size == 0:
        return 0.0

    diffs = (player_onsets[None, :] - ref_onsets[:, None]).ravel()
    candidates = diffs[np.abs(diffs) <= max_offset]
    candidates = np.unique(np.round(np.concatenate(([0.0], candidates)), 3))
    candidates = candidates[np.argsort(np.abs(candidates), kind="stable")]

    best_tau = 0.0
    best_score = -np.inf
    for tau in candidates:
        nearest = np.min(
            np.abs((player_onsets - tau)[None, :] - ref_onsets[:, None]), axis=1
        )
        total = float(np.sum(score_fn(nearest)))
        if total > best_score + 1e-9:
            best_score = total
            best_tau = float(tau)
    return best_tau


def align_onsets(
    ref_onsets: np.ndarray,
    player_onsets: np.ndarray,
    window: float,
    score_fn: Callable[[np.ndarray], np.ndarray],
) -> list[OnsetMatch]:
    """Monotonically match player onsets to reference onsets.

    `window` is the maximum absolute deviation (seconds) at which a match may be
    formed at all (spec §5.1 step 2). `score_fn` maps absolute deviations in
    seconds to [0, 1]; the DP minimises total (1 - score), so the alignment it
    finds is the one that maximises the timing score rather than one that merely
    minimises raw distance.

    Every reference onset appears in the result exactly once, in order.
    """
    ref_onsets = np.asarray(ref_onsets, dtype=np.float64).ravel()
    player_onsets = np.asarray(player_onsets, dtype=np.float64).ravel()
    n, m = ref_onsets.size, player_onsets.size

    if n == 0:
        return []
    if m == 0:
        return [OnsetMatch(i, None, np.inf) for i in range(n)]

    # Pairwise deviation and match cost.
    dev = player_onsets[None, :] - ref_onsets[:, None]  # (n, m), signed
    abs_dev = np.abs(dev)
    match_cost = 1.0 - np.asarray(score_fn(abs_dev), dtype=np.float64)
    match_cost = np.where(abs_dev > window, np.inf, match_cost)

    # DP over (i, j) = first i reference onsets vs first j player onsets.
    inf = np.inf
    acc = np.full((n + 1, m + 1), inf, dtype=np.float64)
    op = np.zeros((n + 1, m + 1), dtype=np.int8)
    acc[0, 0] = 0.0
    for i in range(1, n + 1):
        acc[i, 0] = acc[i - 1, 0] + _SKIP_REF_COST
        op[i, 0] = _OP_SKIP_REF
    for j in range(1, m + 1):
        acc[0, j] = acc[0, j - 1] + _SKIP_PLAYER_COST
        op[0, j] = _OP_SKIP_PLAYER

    for i in range(1, n + 1):
        row_cost = match_cost[i - 1]
        prev = acc[i - 1]
        cur = acc[i]
        cur_op = op[i]
        for j in range(1, m + 1):
            c_match = prev[j - 1] + row_cost[j - 1]
            c_skip_ref = prev[j] + _SKIP_REF_COST
            c_skip_player = cur[j - 1] + _SKIP_PLAYER_COST
            best = c_match
            best_op = _OP_MATCH
            if c_skip_ref < best:
                best = c_skip_ref
                best_op = _OP_SKIP_REF
            if c_skip_player < best:
                best = c_skip_player
                best_op = _OP_SKIP_PLAYER
            cur[j] = best
            cur_op[j] = best_op

    # Backtrack.
    matches: list[OnsetMatch] = []
    i, j = n, m
    while i > 0 or j > 0:
        if i == 0:
            j -= 1
            continue
        if j == 0:
            i -= 1
            matches.append(OnsetMatch(i, None, np.inf))
            continue
        move = op[i, j]
        if move == _OP_MATCH:
            i -= 1
            j -= 1
            matches.append(OnsetMatch(i, j, float(dev[i, j])))
        elif move == _OP_SKIP_REF:
            i -= 1
            matches.append(OnsetMatch(i, None, np.inf))
        else:
            j -= 1

    matches.reverse()
    return matches


def dtw_path(
    x: np.ndarray,
    y: np.ndarray,
    metric: str,
    band_rad: float,
) -> np.ndarray:
    """DTW alignment path between two frame sequences.

    `x` and `y` are (d, N) and (d, M). Returns an ascending (P, 2) array of
    index pairs. The Sakoe-Chiba band keeps DTW from inventing alignments
    between unrelated contours; it is relaxed automatically when the band is
    too narrow to admit any path.
    """
    import librosa

    x = np.atleast_2d(np.asarray(x, dtype=np.float64))
    y = np.atleast_2d(np.asarray(y, dtype=np.float64))
    if x.shape[1] == 0 or y.shape[1] == 0:
        return np.zeros((0, 2), dtype=int)

    try:
        _, wp = librosa.sequence.dtw(
            X=x, Y=y, metric=metric, global_constraints=True, band_rad=band_rad
        )
    except Exception:
        # Length ratio outside the band, or a degenerate sequence.
        _, wp = librosa.sequence.dtw(X=x, Y=y, metric=metric)

    return np.asarray(wp)[::-1]


def build_time_map(
    matches: list[OnsetMatch],
    ref_onsets: np.ndarray,
    player_onsets: np.ndarray,
) -> Callable[[np.ndarray], np.ndarray] | None:
    """Piecewise-linear reference-time -> player-time map from matched onsets.

    This is the "align on the DTW path from timing" step of spec §5.3: the
    loudness envelopes are compared after the player's timeline has been warped
    onto the reference's, so a player who is uniformly late still gets credit
    for putting emphasis in the right places.

    Returns None when there are no matched onsets to build a map from.
    """
    ref_onsets = np.asarray(ref_onsets, dtype=np.float64).ravel()
    player_onsets = np.asarray(player_onsets, dtype=np.float64).ravel()

    anchors = [
        (ref_onsets[mt.ref_index], player_onsets[mt.player_index])
        for mt in matches
        if mt.player_index is not None
    ]
    if not anchors:
        return None

    ref_pts = np.array([a[0] for a in anchors], dtype=np.float64)
    play_pts = np.array([a[1] for a in anchors], dtype=np.float64)

    order = np.argsort(ref_pts, kind="stable")
    ref_pts = ref_pts[order]
    play_pts = play_pts[order]

    # Matching is monotone by construction, but collapse duplicate reference
    # times and enforce non-decreasing player times so np.interp stays valid.
    ref_pts, keep = np.unique(ref_pts, return_index=True)
    play_pts = np.maximum.accumulate(play_pts[keep])

    if ref_pts.size == 1:
        offset = float(play_pts[0] - ref_pts[0])

        def _shift(t: np.ndarray) -> np.ndarray:
            return np.asarray(t, dtype=np.float64) + offset

        return _shift

    head_offset = float(play_pts[0] - ref_pts[0])
    tail_offset = float(play_pts[-1] - ref_pts[-1])

    def _map(t: np.ndarray) -> np.ndarray:
        t = np.asarray(t, dtype=np.float64)
        out = np.interp(t, ref_pts, play_pts)
        # np.interp clamps outside the anchor range, which would flatten the
        # map. Carry the edge offset instead so a global shift is preserved.
        out = np.where(t < ref_pts[0], t + head_offset, out)
        out = np.where(t > ref_pts[-1], t + tail_offset, out)
        return out

    return _map
