"""Lyric input parsing (spec §3.2).

Two input shapes are supported:

* **LRC** — synced lyrics. Every line carries a start timestamp, so no aligner
  is needed. This is the reliable path and the one the MVP should use.
* **Plain text** — one lyric line per text line, no timing. Boundaries have to
  come from somewhere else (see `segment.py`).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

# [mm:ss.xx] / [mm:ss:xx] / [mm:ss] -- the fractional part is 2 or 3 digits.
_TIMESTAMP_RE = re.compile(r"\[(\d{1,3}):([0-5]?\d)(?:[.:](\d{1,3}))?\]")
# [ar:Artist], [ti:Title], [offset:-250], ...
_METADATA_RE = re.compile(r"^\[([a-zA-Z_]+):(.*)\]$")


@dataclass(frozen=True)
class LyricLine:
    """One line of lyrics, with a start time if the source provided one."""

    text: str
    start_ms: int | None = None


@dataclass(frozen=True)
class Lyrics:
    lines: tuple[LyricLine, ...]
    metadata: dict[str, str]

    @property
    def is_timed(self) -> bool:
        """True when every line carries a timestamp."""
        return bool(self.lines) and all(l.start_ms is not None for l in self.lines)

    def __len__(self) -> int:
        return len(self.lines)


def _parse_timestamp(minutes: str, seconds: str, fraction: str | None) -> int:
    total = int(minutes) * 60_000 + int(seconds) * 1000
    if fraction:
        # Right-pad to milliseconds: ".5" -> 500, ".50" -> 500, ".123" -> 123.
        total += int(fraction.ljust(3, "0"))
    return total


def parse_lrc(text: str) -> Lyrics:
    """Parse LRC content.

    Handles repeated timestamps on one line (`[00:12.00][01:04.00] chorus`) and
    the `[offset:±ms]` tag, which shifts every timestamp. Lines are returned in
    time order; metadata-only lines and empty lyric lines are dropped.
    """
    metadata: dict[str, str] = {}
    entries: list[tuple[int, str]] = []

    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue

        stamps = list(_TIMESTAMP_RE.finditer(line))
        if not stamps:
            meta = _METADATA_RE.match(line)
            if meta:
                metadata[meta.group(1).lower()] = meta.group(2).strip()
            continue

        # Lyric text is whatever follows the final timestamp.
        content = line[stamps[-1].end():].strip()
        if not content:
            continue
        for stamp in stamps:
            entries.append(
                (_parse_timestamp(stamp.group(1), stamp.group(2), stamp.group(3)), content)
            )

    # LRC `offset` is milliseconds to shift playback; positive means the lyrics
    # should appear earlier, so it is subtracted from each timestamp.
    offset = 0
    if "offset" in metadata:
        try:
            offset = int(float(metadata["offset"]))
        except ValueError:
            offset = 0

    entries.sort(key=lambda item: item[0])
    lines = tuple(
        LyricLine(text=content, start_ms=max(0, start - offset)) for start, content in entries
    )
    return Lyrics(lines=lines, metadata=metadata)


def parse_plain(text: str) -> Lyrics:
    """Parse plain-text lyrics: one line per lyric line, blanks ignored."""
    lines = tuple(
        LyricLine(text=stripped)
        for stripped in (raw.strip() for raw in text.splitlines())
        if stripped
    )
    return Lyrics(lines=lines, metadata={})


def load_lyrics(path: str | Path) -> Lyrics:
    """Read lyrics from disk, dispatching on file extension."""
    path = Path(path)
    text = path.read_text(encoding="utf-8-sig")
    if path.suffix.lower() == ".lrc":
        lyrics = parse_lrc(text)
        if not lyrics.lines:
            raise ValueError(f"no timed lyric lines found in {path}")
        return lyrics

    lyrics = parse_plain(text)
    if not lyrics.lines:
        raise ValueError(f"no lyric lines found in {path}")
    return lyrics
