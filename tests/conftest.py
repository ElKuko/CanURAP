"""Shared fixtures.

Feature extraction is dominated by pYIN (~0.4 s per line), so the reference
signal and its features are built once per session and reused.
"""

from __future__ import annotations

import numpy as np
import pytest

from canyourap import ScoringConfig, extract_features

from . import synth

SR = 22050


@pytest.fixture(scope="session")
def sr() -> int:
    return SR


@pytest.fixture(scope="session")
def config() -> ScoringConfig:
    return ScoringConfig()


@pytest.fixture(scope="session")
def syllables() -> list[synth.Syllable]:
    return synth.default_syllables(n=12, seed=7)


@pytest.fixture(scope="session")
def reference_audio(syllables) -> np.ndarray:
    return synth.render(syllables, sr=SR, seed=11)


@pytest.fixture(scope="session")
def reference_features(reference_audio, config):
    """The cached artist stem analysis (spec §3.3)."""
    return extract_features(reference_audio, SR, config)
