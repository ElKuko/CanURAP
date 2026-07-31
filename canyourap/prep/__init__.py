"""Offline song preparation (spec §3).

Turns a mixed track plus a lyric sheet into a self-contained song folder the
game can load. Kept separate from the scoring engine: prep needs Demucs (and so
torch), the runtime does not.

    from canyourap.prep import prep_song, SongManifest
"""

from .lyrics import Lyrics, LyricLine, load_lyrics, parse_lrc, parse_plain
from .manifest import MANIFEST_NAME, LineEntry, SongManifest, StaleFeatureCache
from .pipeline import ALIGN_BACKENDS, PrepResult, prep_song
from .segment import Region, bounds_from_starts, detect_regions
from .separate import Stems, demucs_available, find_existing_stems, separate

__all__ = [
    "ALIGN_BACKENDS",
    "LineEntry",
    "LyricLine",
    "Lyrics",
    "MANIFEST_NAME",
    "PrepResult",
    "Region",
    "SongManifest",
    "StaleFeatureCache",
    "Stems",
    "bounds_from_starts",
    "demucs_available",
    "detect_regions",
    "find_existing_stems",
    "load_lyrics",
    "parse_lrc",
    "parse_plain",
    "prep_song",
    "separate",
]
