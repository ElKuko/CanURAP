"""End-to-end song preparation (spec §3, build order step 1).

    audio + lyrics  ->  Demucs  ->  line boundaries  ->  cached features  ->  song.json

Everything here runs offline, once per song. At game time nothing in this module
is touched: the runtime loads `song.json`, reads the npz caches, and only
analyses the player's own microphone chunks.
"""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from ..config import DEFAULT_CONFIG, ScoringConfig
from ..features import extract_features
from .lyrics import Lyrics, load_lyrics
from .manifest import LineEntry, SongManifest
from .segment import (
    Region,
    activity_level,
    activity_mask,
    bounds_from_starts,
    fit_regions_to_count,
    frame_rms,
    mask_to_regions,
)
from .separate import INSTRUMENTAL_NAME, VOCALS_NAME, Stems, find_existing_stems, separate

ALIGN_BACKENDS = ("auto", "lrc", "energy", "bounds")

# A reference line the scorer cannot work with usefully. Timing needs onsets;
# one onset means the timing score is a single sample.
_MIN_LINE_MS = 300
_MIN_ONSETS = 2


@dataclass(frozen=True)
class PrepResult:
    manifest: SongManifest
    directory: Path
    warnings: tuple[str, ...]

    @property
    def ok(self) -> bool:
        return not self.warnings


def _log(progress: Callable[[str], None] | None, message: str) -> None:
    if progress is not None:
        progress(message)


def _load_audio(path: Path, config: ScoringConfig) -> np.ndarray:
    import librosa

    y, _sr = librosa.load(str(path), sr=config.analysis_sr, mono=True)
    return np.asarray(y, dtype=np.float64)


def _resolve_stems(
    audio: Path | None,
    out_dir: Path,
    stems_dir: Path | None,
    force: bool,
    progress: Callable[[str], None] | None,
    **separate_kwargs,
) -> Stems:
    """Find usable stems, separating with Demucs only when necessary."""
    if stems_dir is not None:
        existing = find_existing_stems(stems_dir)
        if existing is None:
            raise FileNotFoundError(
                f"{stems_dir} must contain both {VOCALS_NAME} and {INSTRUMENTAL_NAME}"
            )
        if Path(stems_dir).resolve() != out_dir.resolve():
            _log(progress, f"copying stems from {stems_dir}")
            shutil.copy2(existing.vocals, out_dir / VOCALS_NAME)
            shutil.copy2(existing.instrumental, out_dir / INSTRUMENTAL_NAME)
        return Stems(vocals=out_dir / VOCALS_NAME, instrumental=out_dir / INSTRUMENTAL_NAME)

    if not force:
        existing = find_existing_stems(out_dir)
        if existing is not None:
            _log(progress, "reusing stems already in the output folder")
            return existing

    if audio is None:
        raise ValueError("no audio file given and no existing stems to reuse")

    _log(progress, "running Demucs (this is the slow part)")
    return separate(audio, out_dir, **separate_kwargs)


def _bounds_from_file(path: Path, n_lines: int) -> list[tuple[int, int]]:
    """Read hand-authored `[{start_ms, end_ms}, ...]` boundaries."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(data, dict):  # tolerate {"lines": [...]}
        data = data["lines"]
    bounds = [(int(item["start_ms"]), int(item["end_ms"])) for item in data]
    if len(bounds) != n_lines:
        raise ValueError(
            f"{path} has {len(bounds)} boundaries but the lyrics have {n_lines} lines"
        )
    return bounds


def _choose_backend(align: str, lyrics: Lyrics, bounds_path: Path | None) -> str:
    if align not in ALIGN_BACKENDS:
        raise ValueError(f"unknown align backend {align!r}; expected one of {ALIGN_BACKENDS}")
    if align != "auto":
        return align
    if bounds_path is not None:
        return "bounds"
    return "lrc" if lyrics.is_timed else "energy"


def _derive_bounds(
    backend: str,
    lyrics: Lyrics,
    rms: np.ndarray,
    config: ScoringConfig,
    stem_duration_ms: int,
    bounds_path: Path | None,
    level: float,
    trim_ends: bool,
) -> list[tuple[int, int]]:
    n_lines = len(lyrics)

    if backend == "bounds":
        if bounds_path is None:
            raise ValueError("align='bounds' requires a boundary file")
        return _bounds_from_file(bounds_path, n_lines)

    if backend == "lrc":
        if not lyrics.is_timed:
            raise ValueError(
                "align='lrc' needs synced lyrics; this file has no timestamps. "
                "Use an .lrc file, supply --bounds, or fall back to --align energy."
            )
        starts = [int(line.start_ms) for line in lyrics.lines]  # type: ignore[arg-type]
        return bounds_from_starts(
            starts,
            stem_duration_ms,
            rms,
            config.hop_seconds,
            level,
            trim_ends=trim_ends,
        )

    # energy
    regions = mask_to_regions(activity_mask(rms, level), config.hop_seconds)
    if not regions:
        raise ValueError(
            "no vocal activity detected in the stem -- check that vocals.wav is "
            "really the vocal stem and not silence"
        )
    fitted: list[Region] = fit_regions_to_count(regions, n_lines, rms, config.hop_seconds)
    return [(int(round(r.start * 1000)), int(round(r.end * 1000))) for r in fitted]


def prep_song(
    audio: str | Path | None,
    lyrics: str | Path,
    out_dir: str | Path,
    title: str,
    artist: str = "",
    bpm: float | None = None,
    align: str = "auto",
    stems_dir: str | Path | None = None,
    bounds_path: str | Path | None = None,
    config: ScoringConfig = DEFAULT_CONFIG,
    pad_ms: int = 500,
    threshold_db: float = -40.0,
    trim_ends: bool = True,
    keep_vocals: bool = True,
    force: bool = False,
    progress: Callable[[str], None] | None = None,
    **separate_kwargs,
) -> PrepResult:
    """Prepare one song and return its manifest plus any quality warnings.

    Warnings are not fatal -- prep still writes a playable folder -- but each one
    marks a line the scorer will handle badly, so they are worth reading before
    putting a song in front of a player.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    lyric_sheet = load_lyrics(lyrics)
    _log(progress, f"{len(lyric_sheet)} lyric lines")

    stems = _resolve_stems(
        Path(audio) if audio is not None else None,
        out_dir,
        Path(stems_dir) if stems_dir is not None else None,
        force,
        progress,
        **separate_kwargs,
    )

    _log(progress, "loading vocal stem")
    vocals = _load_audio(stems.vocals, config)
    stem_duration_ms = int(round(vocals.size / config.analysis_sr * 1000))
    rms = frame_rms(vocals, config)
    level = activity_level(rms, threshold_db, config)

    backend = _choose_backend(align, lyric_sheet, Path(bounds_path) if bounds_path else None)
    _log(progress, f"deriving line boundaries via '{backend}'")
    bounds = _derive_bounds(
        backend,
        lyric_sheet,
        rms,
        config,
        stem_duration_ms,
        Path(bounds_path) if bounds_path else None,
        level,
        trim_ends,
    )

    warnings: list[str] = []
    if backend == "energy":
        warnings.append(
            "line boundaries were guessed from vocal energy, not aligned to the "
            "words -- check start/end times before playtesting this song"
        )

    entries: list[LineEntry] = []
    for index, (line, (start_ms, end_ms)) in enumerate(zip(lyric_sheet.lines, bounds)):
        _log(progress, f"line {index + 1}/{len(bounds)}: extracting features")

        lo = max(0, int(start_ms / 1000.0 * config.analysis_sr))
        hi = min(vocals.size, int(end_ms / 1000.0 * config.analysis_sr))
        chunk = vocals[lo:hi] if hi > lo else np.zeros(0, dtype=np.float64)

        features = extract_features(chunk, config.analysis_sr, config)

        preview = line.text if len(line.text) <= 40 else line.text[:37] + "..."
        if end_ms - start_ms < _MIN_LINE_MS:
            warnings.append(
                f"line {index} ({preview!r}) is only {end_ms - start_ms} ms long"
            )
        if features.is_silent:
            warnings.append(
                f"line {index} ({preview!r}) has no vocal energy in the stem -- "
                "a player can never score above 0 on it"
            )
        elif features.onsets.size < _MIN_ONSETS:
            warnings.append(
                f"line {index} ({preview!r}) has {features.onsets.size} detected "
                "onset(s); timing scoring will be unreliable"
            )

        features_name = f"line_{index:03d}_features.npz"
        features.save(out_dir / features_name)
        entries.append(
            LineEntry(
                index=index,
                text=line.text,
                start_ms=int(start_ms),
                end_ms=int(end_ms),
                features=features_name,
            )
        )

    overlaps = [
        f"line {a.index}->{b.index}"
        for a, b in zip(entries, entries[1:])
        if b.start_ms < a.end_ms
    ]
    if overlaps:
        warnings.append("overlapping line windows: " + ", ".join(overlaps))

    if not keep_vocals:
        (out_dir / VOCALS_NAME).unlink(missing_ok=True)

    manifest = SongManifest(
        title=title,
        artist=artist or lyric_sheet.metadata.get("ar", ""),
        instrumental=INSTRUMENTAL_NAME,
        lines=tuple(entries),
        bpm=bpm,
        vocals=VOCALS_NAME if keep_vocals else None,
        pad_ms=pad_ms,
        feature_fingerprint=config.feature_fingerprint(),
        feature_config=config.feature_config(),
        root=out_dir,
    )
    manifest.save(out_dir)
    _log(progress, f"wrote {out_dir / 'song.json'}")

    return PrepResult(manifest=manifest, directory=out_dir, warnings=tuple(warnings))
