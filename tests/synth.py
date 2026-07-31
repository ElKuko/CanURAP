"""Synthetic 'rap-like' audio for tests.

Real vocal stems can't live in the repo, so the test suite builds signals with
the properties the scorer actually keys on: sharp syllable attacks (onsets), a
harmonic voiced body (pitch + timbre), and a varying amplitude envelope
(dynamics). Onset times are known exactly, so timing assertions are exact.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Syllable:
    start: float  # seconds, from the top of the generated buffer
    duration: float
    f0: float  # Hz
    amplitude: float


DEFAULT_PERIODS: tuple[float, ...] = (0.14, 0.20, 0.28, 0.36)


# (centre Hz, bandwidth Hz, amplitude) -- a neutral vowel-ish spectral envelope.
_FORMANTS: tuple[tuple[float, float, float], ...] = (
    (700.0, 130.0, 1.0),
    (1220.0, 180.0, 0.55),
    (2600.0, 260.0, 0.28),
)


def _formant_gain(freq: float) -> float:
    """Fixed spectral envelope, independent of f0."""
    gain = 0.02
    for centre, bandwidth, amp in _FORMANTS:
        gain += amp / (1.0 + ((freq - centre) / bandwidth) ** 2)
    return gain


def _syllable_duration(rng: np.random.Generator, period: float) -> float:
    """Keep syllables comfortably shorter than the gap that follows them."""
    high = min(0.16, period * 0.7)
    low = min(0.08, high * 0.8)
    return float(rng.uniform(low, high))


def default_syllables(
    n: int = 12,
    lead_silence: float = 0.4,
    periods: tuple[float, ...] = DEFAULT_PERIODS,
    seed: int = 7,
) -> list[Syllable]:
    """A stream of syllables with irregular spacing, jitter and dynamics.

    The spacing must be irregular. On a metronomic syllable grid, a take shifted
    by roughly one period is indistinguishable from an on-time take, so timing
    tests on such a signal measure nothing.
    """
    rng = np.random.default_rng(seed)
    syllables: list[Syllable] = []
    t = lead_silence
    for i in range(n):
        period = float(rng.choice(periods))
        # Small human jitter keeps the rhythm from being perfectly gridded.
        jitter = float(rng.uniform(-0.012, 0.012))
        # Pitch wanders within a few semitones of a male rap register.
        semitone = float(rng.uniform(-3.0, 3.0))
        f0 = 130.0 * (2.0 ** (semitone / 12.0))
        # Dynamics: emphasise every fourth syllable, plus variation.
        emphasis = 1.0 if i % 4 == 0 else 0.62
        amplitude = emphasis * float(rng.uniform(0.85, 1.0))
        syllables.append(
            Syllable(
                start=t + jitter,
                duration=_syllable_duration(rng, period),
                f0=f0,
                amplitude=amplitude,
            )
        )
        t += period
    return syllables


def render(
    syllables: list[Syllable],
    sr: int = 22050,
    total_duration: float | None = None,
    tail_silence: float = 0.4,
    noise_floor: float = 1e-4,
    seed: int = 11,
) -> np.ndarray:
    """Render syllables into a mono buffer."""
    rng = np.random.default_rng(seed)
    if total_duration is None:
        last = max(s.start + s.duration for s in syllables)
        total_duration = last + tail_silence
    n_samples = int(round(total_duration * sr))
    y = rng.normal(0.0, noise_floor, n_samples)

    for syl in syllables:
        n = int(round(syl.duration * sr))
        i0 = int(round(syl.start * sr))
        if n <= 0 or i0 >= n_samples:
            continue
        t = np.arange(n) / sr

        # Harmonic stack shaped by a *fixed* formant envelope. The formants must
        # not move with f0: in a real voice the vocal tract resonances stay put
        # when pitch changes, which is what makes MFCC timbre comparison roughly
        # pitch-invariant. A plain 1/k stack entangles pitch and timbre and
        # would make register-invariance untestable.
        wave = np.zeros(n)
        for k in range(1, 25):
            freq = syl.f0 * k
            if freq >= 0.45 * sr:
                break
            wave += _formant_gain(freq) * np.sin(2.0 * np.pi * freq * t)
        wave /= np.max(np.abs(wave)) + 1e-12

        # Percussive attack transient -> a detectable onset.
        attack_n = max(1, int(round(0.005 * sr)))
        burst = np.zeros(n)
        burst[:attack_n] = rng.normal(0.0, 0.6, attack_n)

        env = np.ones(n)
        env[:attack_n] = np.linspace(0.0, 1.0, attack_n)
        decay_n = max(1, int(round(0.6 * n)))
        env[n - decay_n :] *= np.linspace(1.0, 0.05, decay_n)

        seg = syl.amplitude * env * (wave + burst)
        i1 = min(i0 + n, n_samples)
        y[i0:i1] += seg[: i1 - i0]

    peak = float(np.max(np.abs(y)))
    if peak > 0:
        y = 0.9 * y / peak
    return y


def synth_line(
    sr: int = 22050,
    n_syllables: int = 12,
    lead_silence: float = 0.4,
    tail_silence: float = 0.4,
    seed: int = 7,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (audio, true_onset_times_seconds)."""
    syllables = default_syllables(n=n_syllables, lead_silence=lead_silence, seed=seed)
    y = render(syllables, sr=sr, tail_silence=tail_silence, seed=seed + 4)
    onsets = np.array([s.start for s in syllables], dtype=np.float64)
    return y, onsets


def transpose(syllables: list[Syllable], semitones: float) -> list[Syllable]:
    """Same performance in a different vocal register (spec §8.2)."""
    factor = 2.0 ** (semitones / 12.0)
    return [
        Syllable(s.start, s.duration, s.f0 * factor, s.amplitude) for s in syllables
    ]


def flatten_dynamics(syllables: list[Syllable], amplitude: float = 0.9):
    """Same notes and timing, no emphasis."""
    return [Syllable(s.start, s.duration, s.f0, amplitude) for s in syllables]


def add_extra_syllables(syllables: list[Syllable]) -> list[Syllable]:
    """Insert a syllable midway through every gap.

    Models the 'machine-gun every syllable' exploit: the reference onsets are
    all still hit, but roughly twice as many are produced.
    """
    out = list(syllables)
    for a, b in zip(syllables, syllables[1:]):
        out.append(
            Syllable(
                start=0.5 * (a.start + b.start),
                duration=a.duration,
                f0=a.f0,
                amplitude=a.amplitude,
            )
        )
    return sorted(out, key=lambda s: s.start)


def shift(y: np.ndarray, sr: int, seconds: float) -> np.ndarray:
    """Shift audio in time, keeping the buffer length identical.

    Positive `seconds` delays the performance. Content is preserved as long as
    the shift is smaller than the lead/tail silence.
    """
    n = int(round(seconds * sr))
    out = np.zeros_like(y)
    if n == 0:
        return y.copy()
    if n > 0:
        if n >= y.size:
            return out
        out[n:] = y[: y.size - n]
    else:
        n = -n
        if n >= y.size:
            return out
        out[: y.size - n] = y[n:]
    return out


def silence(duration: float, sr: int = 22050) -> np.ndarray:
    return np.zeros(int(round(duration * sr)), dtype=np.float64)


def quiet_noise(duration: float, sr: int = 22050, level: float = 1e-4, seed: int = 3):
    """Room tone: not digital silence, but no vocal energy either."""
    rng = np.random.default_rng(seed)
    return rng.normal(0.0, level, int(round(duration * sr)))


@dataclass(frozen=True)
class SongLine:
    """Ground-truth boundaries of one line inside a synthetic stem."""

    start: float
    end: float
    text: str


def synth_song(
    n_lines: int = 4,
    sr: int = 22050,
    gap: float = 0.9,
    lead: float = 0.6,
    tail: float = 0.6,
    syllables_per_line: int = 8,
    seed: int = 5,
) -> tuple[np.ndarray, list[SongLine]]:
    """A multi-line vocal stem with known line boundaries.

    Models what Demucs hands the prep pipeline: bursts of rapping separated by
    near-silence. The gaps are wide enough to be unambiguous line breaks, so
    boundary detection can be asserted against exact ground truth.
    """
    rng = np.random.default_rng(seed)
    chunks: list[np.ndarray] = [quiet_noise(lead, sr=sr, seed=seed)]
    lines: list[SongLine] = []
    t = lead

    for i in range(n_lines):
        # The lead must exceed default_syllables' +/-12 ms jitter, or the first
        # syllable of a line lands at a negative sample index.
        syllables = default_syllables(
            n=syllables_per_line, lead_silence=0.05, seed=seed + i * 13
        )
        audio = render(syllables, sr=sr, tail_silence=0.05, seed=seed + i * 7 + 1)
        chunks.append(audio)
        duration = audio.size / sr
        lines.append(SongLine(start=t, end=t + duration, text=f"line number {i}"))
        t += duration

        if i < n_lines - 1:
            chunks.append(quiet_noise(gap, sr=sr, seed=seed + 100 + i))
            t += gap

    chunks.append(quiet_noise(tail, sr=sr, seed=seed + 999))
    y = np.concatenate(chunks)

    # Keep the noise floor genuinely inaudible relative to the singing so the
    # activity threshold has real headroom, mirroring a clean vocal stem.
    peak = float(np.max(np.abs(y)))
    if peak > 0:
        y = 0.9 * y / peak
    return y, lines


def to_lrc(lines: list[SongLine], offset_ms: int = 0) -> str:
    """Render ground-truth lines as an LRC file."""
    out = ["[ar:Test Artist]", "[ti:Test Song]"]
    if offset_ms:
        out.append(f"[offset:{offset_ms}]")
    for line in lines:
        start = line.start + offset_ms / 1000.0
        minutes = int(start // 60)
        seconds = start - minutes * 60
        out.append(f"[{minutes:02d}:{seconds:05.2f}] {line.text}")
    return "\n".join(out) + "\n"
