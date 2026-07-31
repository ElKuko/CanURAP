"""The `song.json` manifest (spec §3).

A prepared song is a self-contained folder:

    my-song/
      song.json
      instrumental.wav      <- playback
      vocals.wav            <- reference stem (kept for re-prep and debugging)
      line_000_features.npz <- cached reference features, one per line
      ...

The manifest is the only thing the game needs to read; the scorer consumes the
npz files through `LineFeatures.load`.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..config import DEFAULT_CONFIG, ScoringConfig
from ..types import LineFeatures

MANIFEST_NAME = "song.json"
SCHEMA_VERSION = 1


class StaleFeatureCache(RuntimeError):
    """Cached features were built with incompatible analysis settings."""


@dataclass(frozen=True)
class LineEntry:
    """One scoreable line (spec §3 manifest format)."""

    index: int
    text: str
    start_ms: int
    end_ms: int
    features: str  # filename, relative to the song folder

    @property
    def duration_ms(self) -> int:
        return self.end_ms - self.start_ms

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "text": self.text,
            "start_ms": self.start_ms,
            "end_ms": self.end_ms,
            "features": self.features,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "LineEntry":
        return cls(
            index=int(data["index"]),
            text=str(data["text"]),
            start_ms=int(data["start_ms"]),
            end_ms=int(data["end_ms"]),
            features=str(data["features"]),
        )


@dataclass(frozen=True)
class SongManifest:
    title: str
    artist: str
    instrumental: str
    lines: tuple[LineEntry, ...]
    bpm: float | None = None
    vocals: str | None = None
    # Runtime slices the player's mic with this much padding either side
    # (spec §4/§8.6) so an early entry is a timing deviation, not a miss.
    pad_ms: int = 500
    # Analysis provenance -- see ScoringConfig.feature_fingerprint.
    feature_fingerprint: str = ""
    feature_config: dict[str, Any] = field(default_factory=dict)
    schema_version: int = SCHEMA_VERSION
    root: Path | None = None  # set on load; not serialised

    # ---- Paths ------------------------------------------------------------
    def _resolve(self, name: str) -> Path:
        if self.root is None:
            raise ValueError("manifest has no root; load it with SongManifest.load")
        return self.root / name

    def instrumental_path(self) -> Path:
        return self._resolve(self.instrumental)

    def vocals_path(self) -> Path | None:
        return self._resolve(self.vocals) if self.vocals else None

    def features_path(self, line: LineEntry) -> Path:
        return self._resolve(line.features)

    def load_features(self, line: LineEntry) -> LineFeatures:
        return LineFeatures.load(self.features_path(line))

    # ---- Validation -------------------------------------------------------
    def check_config(self, config: ScoringConfig = DEFAULT_CONFIG) -> None:
        """Raise if `config` would produce features incomparable to the cache.

        Feature extraction settings are baked into the npz files at prep time.
        Changing `hop_length` or `pitch_fmax_hz` and then scoring against an old
        cache silently compares mismatched frame grids, so this fails loudly
        instead. Scoring weights and falloff thresholds are not covered -- those
        are meant to be retuned freely.
        """
        if not self.feature_fingerprint:
            return  # manifest predates fingerprinting; nothing to check
        current = config.feature_fingerprint()
        if current != self.feature_fingerprint:
            differing = [
                f"{key}: cached={self.feature_config.get(key)!r} current={value!r}"
                for key, value in config.feature_config().items()
                if self.feature_config.get(key) != value
            ]
            raise StaleFeatureCache(
                f"'{self.title}' was prepped with different analysis settings "
                f"({self.feature_fingerprint} != {current}). Re-run prep for this song. "
                + ("Differences -- " + "; ".join(differing) if differing else "")
            )

    # ---- Serialisation ----------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "schema_version": self.schema_version,
            "title": self.title,
            "artist": self.artist,
            "bpm": self.bpm,
            "instrumental": self.instrumental,
            "pad_ms": self.pad_ms,
            "feature_fingerprint": self.feature_fingerprint,
            "feature_config": self.feature_config,
            "lines": [line.to_dict() for line in self.lines],
        }
        if self.vocals:
            data["vocals"] = self.vocals
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any], root: Path | None = None) -> "SongManifest":
        return cls(
            title=str(data.get("title", "")),
            artist=str(data.get("artist", "")),
            instrumental=str(data["instrumental"]),
            lines=tuple(LineEntry.from_dict(item) for item in data.get("lines", [])),
            bpm=(float(data["bpm"]) if data.get("bpm") is not None else None),
            vocals=(str(data["vocals"]) if data.get("vocals") else None),
            pad_ms=int(data.get("pad_ms", 500)),
            feature_fingerprint=str(data.get("feature_fingerprint", "")),
            feature_config=dict(data.get("feature_config", {})),
            schema_version=int(data.get("schema_version", SCHEMA_VERSION)),
            root=root,
        )

    def save(self, directory: str | Path) -> Path:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / MANIFEST_NAME
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh, indent=2)
            fh.write("\n")
        return path

    @classmethod
    def load(cls, path: str | Path) -> "SongManifest":
        """Load a manifest from a song folder or a direct `song.json` path."""
        path = Path(path)
        if path.is_dir():
            path = path / MANIFEST_NAME
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        return cls.from_dict(data, root=path.parent)
