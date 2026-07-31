"""Vocal separation via Demucs (spec §3.1).

Demucs pulls in torch, which the scoring engine has no use for. It is therefore
invoked as a subprocess rather than imported, so `pip install canyourap` stays
light and prep is the only stage that needs the heavy stack:

    pip install demucs

`--two-stems=vocals` gives exactly the two files the game needs -- the reference
stem and the playback track -- in one pass, instead of separating drums/bass/
other and summing them back together.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

VOCALS_NAME = "vocals.wav"
INSTRUMENTAL_NAME = "instrumental.wav"

# What Demucs calls the residual when run with --two-stems=vocals.
_DEMUCS_RESIDUAL = "no_vocals.wav"

Runner = Callable[[Sequence[str]], int]


@dataclass(frozen=True)
class Stems:
    vocals: Path
    instrumental: Path


class DemucsNotAvailable(RuntimeError):
    pass


def _default_runner(command: Sequence[str]) -> int:
    process = subprocess.run(list(command), check=False)
    return process.returncode


def demucs_available() -> bool:
    """True if `python -m demucs` can be imported in this interpreter."""
    probe = subprocess.run(
        [sys.executable, "-c", "import demucs"],
        capture_output=True,
        check=False,
    )
    return probe.returncode == 0


def find_existing_stems(directory: str | Path) -> Stems | None:
    """Return stems already sitting in `directory`, if both are present.

    Lets prep be re-run (new lyrics, retuned features) without paying for
    separation again, and lets stems produced by hand or by another tool be
    dropped straight in.
    """
    directory = Path(directory)
    vocals = directory / VOCALS_NAME
    instrumental = directory / INSTRUMENTAL_NAME
    if vocals.is_file() and instrumental.is_file():
        return Stems(vocals=vocals, instrumental=instrumental)
    return None


def separate(
    audio_path: str | Path,
    out_dir: str | Path,
    model: str = "htdemucs",
    device: str | None = None,
    jobs: int = 1,
    runner: Runner = _default_runner,
) -> Stems:
    """Split `audio_path` into `vocals.wav` + `instrumental.wav` inside `out_dir`.

    `runner` is injectable so the pipeline can be tested without Demucs
    installed.
    """
    audio_path = Path(audio_path)
    out_dir = Path(out_dir)
    if not audio_path.is_file():
        raise FileNotFoundError(f"input audio not found: {audio_path}")
    out_dir.mkdir(parents=True, exist_ok=True)

    work_dir = out_dir / "_demucs"
    command = [
        sys.executable,
        "-m",
        "demucs",
        "--two-stems=vocals",
        "-n",
        model,
        "-o",
        str(work_dir),
        # Flatten Demucs' <model>/<track>/<stem>.wav layout to <model>/<stem>.wav.
        "--filename",
        "{stem}.{ext}",
        "-j",
        str(jobs),
    ]
    if device:
        command += ["-d", device]
    command.append(str(audio_path))

    code = runner(command)
    if code != 0:
        raise DemucsNotAvailable(
            f"demucs exited with code {code}. Install it with `pip install demucs` "
            "(this pulls in torch), or pre-separate the track yourself and pass "
            "--stems <dir> containing vocals.wav and instrumental.wav."
        )

    produced = work_dir / model
    vocals_src = produced / VOCALS_NAME
    residual_src = produced / _DEMUCS_RESIDUAL
    if not vocals_src.is_file() or not residual_src.is_file():
        raise RuntimeError(
            f"demucs finished but expected outputs are missing under {produced}. "
            f"Looked for {VOCALS_NAME} and {_DEMUCS_RESIDUAL}."
        )

    stems = Stems(vocals=out_dir / VOCALS_NAME, instrumental=out_dir / INSTRUMENTAL_NAME)
    shutil.move(str(vocals_src), stems.vocals)
    shutil.move(str(residual_src), stems.instrumental)
    shutil.rmtree(work_dir, ignore_errors=True)
    return stems
