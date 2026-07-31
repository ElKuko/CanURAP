#!/usr/bin/env python3
"""Latency check against the spec §6 budget: 500 ms per line.

Reference features are cached at prep time, so the runtime cost is one feature
extraction of the player's chunk plus the alignments.

    python3 scripts/bench_scoring.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from canyourap import ScoringConfig, extract_features, score_line  # noqa: E402
from tests import synth  # noqa: E402

SR = 22050
BUDGET_MS = 500.0


def main() -> int:
    config = ScoringConfig()
    worst = 0.0

    print(f"{'line':>8}  {'extract':>9}  {'score':>9}  {'total':>9}  budget")
    for n_syllables in (6, 12, 20, 30):
        syllables = synth.default_syllables(n=n_syllables, seed=7)
        audio = synth.render(syllables, sr=SR, seed=11)
        duration = audio.size / SR

        reference = extract_features(audio, SR, config)  # cached at prep time
        score_line(reference, reference, config=config)  # warm up numba

        t0 = time.perf_counter()
        player = extract_features(audio, SR, config)
        t1 = time.perf_counter()
        score_line(player, reference, config=config)
        t2 = time.perf_counter()

        extract_ms = (t1 - t0) * 1000.0
        score_ms = (t2 - t1) * 1000.0
        total_ms = extract_ms + score_ms
        worst = max(worst, total_ms)

        status = "ok" if total_ms <= BUDGET_MS else "OVER"
        print(
            f"{duration:7.2f}s  {extract_ms:8.1f}ms  {score_ms:8.1f}ms  "
            f"{total_ms:8.1f}ms  {status}"
        )

    print(f"\nworst case {worst:.0f} ms against a {BUDGET_MS:.0f} ms budget")
    return 0 if worst <= BUDGET_MS else 1


if __name__ == "__main__":
    raise SystemExit(main())
