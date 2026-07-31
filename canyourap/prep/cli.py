"""Command-line entry point for the prep pipeline (spec §6).

    python -m canyourap.prep --audio song.mp3 --lyrics song.lrc \
        --out songs/my-song --title "My Song" --artist "Someone"
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from ..config import DEFAULT_CONFIG, ScoringConfig
from .pipeline import ALIGN_BACKENDS, prep_song
from .separate import demucs_available


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m canyourap.prep",
        description="Prepare a song for Can You Rap: separate stems, find line "
        "boundaries, cache reference features, write song.json.",
    )
    parser.add_argument("--audio", type=Path, help="original mixed track (mp3/wav/flac)")
    parser.add_argument(
        "--lyrics", type=Path, required=True, help="lyrics as .lrc (synced) or .txt"
    )
    parser.add_argument("--out", type=Path, required=True, help="song folder to write")
    parser.add_argument("--title", help="song title (defaults to the folder name)")
    parser.add_argument("--artist", default="", help="artist name")
    parser.add_argument("--bpm", type=float, default=None)

    parser.add_argument(
        "--align",
        choices=ALIGN_BACKENDS,
        default="auto",
        help="how to find line boundaries: 'lrc' uses synced timestamps, "
        "'energy' guesses from vocal activity, 'bounds' reads --bounds. "
        "'auto' picks lrc when the lyrics are timed (default: auto)",
    )
    parser.add_argument(
        "--bounds",
        type=Path,
        help="JSON list of {start_ms, end_ms} objects, one per lyric line",
    )
    parser.add_argument(
        "--stems",
        type=Path,
        help="folder holding pre-separated vocals.wav + instrumental.wav "
        "(skips Demucs entirely)",
    )
    parser.add_argument(
        "--force", action="store_true", help="re-run separation even if stems exist"
    )
    parser.add_argument(
        "--no-keep-vocals",
        action="store_true",
        help="delete vocals.wav after feature extraction (features are already "
        "cached; the stem is only needed to re-prep)",
    )
    parser.add_argument(
        "--no-trim-ends",
        action="store_true",
        help="keep each line running until the next one starts instead of "
        "trimming back to where singing stops",
    )
    parser.add_argument(
        "--threshold-db",
        type=float,
        default=-40.0,
        help="vocal-activity threshold relative to stem peak (default: -40)",
    )
    parser.add_argument(
        "--pad-ms",
        type=int,
        default=500,
        help="mic-slice padding recorded in the manifest for the runtime "
        "(spec §4, default: 500)",
    )
    parser.add_argument("--config", type=Path, help="ScoringConfig JSON to analyse with")
    parser.add_argument("--model", default="htdemucs", help="Demucs model name")
    parser.add_argument("--device", default=None, help="Demucs device, e.g. cuda or cpu")
    parser.add_argument("--quiet", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.audio is None and args.stems is None and args.out.joinpath("vocals.wav").is_file() is False:
        print(
            "error: give --audio to separate a track, or --stems to use "
            "pre-separated files.",
            file=sys.stderr,
        )
        return 2

    if args.audio is not None and args.stems is None and not demucs_available():
        print(
            "error: demucs is not installed, so --audio cannot be separated.\n"
            "  pip install demucs        (pulls in torch, ~2 GB)\n"
            "or separate the track elsewhere and pass "
            "--stems <dir with vocals.wav + instrumental.wav>.",
            file=sys.stderr,
        )
        return 3

    config = ScoringConfig.load(args.config) if args.config else DEFAULT_CONFIG
    progress = None if args.quiet else (lambda message: print(f"  {message}", flush=True))

    try:
        result = prep_song(
            audio=args.audio,
            lyrics=args.lyrics,
            out_dir=args.out,
            title=args.title or args.out.name,
            artist=args.artist,
            bpm=args.bpm,
            align=args.align,
            stems_dir=args.stems,
            bounds_path=args.bounds,
            config=config,
            pad_ms=args.pad_ms,
            threshold_db=args.threshold_db,
            trim_ends=not args.no_trim_ends,
            keep_vocals=not args.no_keep_vocals,
            force=args.force,
            progress=progress,
            model=args.model,
            device=args.device,
        )
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    lines = result.manifest.lines
    total_ms = sum(line.duration_ms for line in lines)
    print(
        f"\nPrepared '{result.manifest.title}': {len(lines)} lines, "
        f"{total_ms / 1000:.1f}s of reference vocal -> {result.directory}"
    )
    if result.warnings:
        print(f"\n{len(result.warnings)} warning(s):", file=sys.stderr)
        for warning in result.warnings:
            print(f"  - {warning}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
