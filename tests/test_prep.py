"""End-to-end song preparation (spec §3, build order step 1).

The load-bearing test here is `test_prepared_features_score_the_stem_at_100`:
prep is only correct if the features it caches are the ones the scorer expects,
and the spec §9 identity check is what proves the two halves fit together.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
import soundfile as sf

from canyourap import ScoringConfig, score_line
from canyourap.prep import SongManifest, StaleFeatureCache, prep_song
from canyourap.prep.manifest import MANIFEST_NAME
from canyourap.prep.separate import DemucsNotAvailable, separate

from . import synth

SR = 22050


@pytest.fixture(scope="module")
def song():
    return synth.synth_song(n_lines=4, sr=SR)


@pytest.fixture(scope="module")
def stems_dir(song, tmp_path_factory):
    """A folder of pre-separated stems, as Demucs would leave behind."""
    audio, _ = song
    directory = tmp_path_factory.mktemp("stems")
    sf.write(directory / "vocals.wav", audio, SR)
    # The instrumental is never analysed by prep; content is irrelevant.
    sf.write(directory / "instrumental.wav", np.zeros_like(audio), SR)
    return directory


@pytest.fixture(scope="module")
def lrc_path(song, tmp_path_factory):
    _, lines = song
    path = tmp_path_factory.mktemp("lyrics") / "song.lrc"
    path.write_text(synth.to_lrc(lines), encoding="utf-8")
    return path


@pytest.fixture(scope="module")
def prepared(stems_dir, lrc_path, tmp_path_factory):
    out = tmp_path_factory.mktemp("prepared") / "test-song"
    return prep_song(
        audio=None,
        lyrics=lrc_path,
        out_dir=out,
        title="Test Song",
        artist="Test Artist",
        bpm=92,
        stems_dir=stems_dir,
    )


# ---- Manifest shape -------------------------------------------------------

def test_writes_a_loadable_song_folder(prepared):
    manifest_path = prepared.directory / MANIFEST_NAME
    assert manifest_path.is_file()

    loaded = SongManifest.load(prepared.directory)
    assert loaded.title == "Test Song"
    assert loaded.artist == "Test Artist"
    assert loaded.bpm == 92
    assert loaded.instrumental_path().is_file()


def test_manifest_matches_the_spec_format(prepared):
    """Spec §3 names these keys explicitly; the frontend will read them."""
    data = json.loads((prepared.directory / MANIFEST_NAME).read_text())
    assert {"title", "artist", "bpm", "instrumental", "lines"} <= set(data)
    for line in data["lines"]:
        assert {"index", "text", "start_ms", "end_ms", "features"} <= set(line)


def test_one_line_per_lyric_line(prepared, song):
    _, lines = song
    assert len(prepared.manifest.lines) == len(lines)
    assert [l.text for l in prepared.manifest.lines] == [l.text for l in lines]
    assert [l.index for l in prepared.manifest.lines] == list(range(len(lines)))


def test_line_windows_match_the_truth(prepared, song):
    _, lines = song
    for entry, truth in zip(prepared.manifest.lines, lines):
        assert entry.start_ms / 1000.0 == pytest.approx(truth.start, abs=0.10)
        assert entry.end_ms / 1000.0 == pytest.approx(truth.end, abs=0.25)


def test_line_windows_do_not_overlap(prepared):
    lines = prepared.manifest.lines
    assert all(b.start_ms >= a.end_ms for a, b in zip(lines, lines[1:]))


def test_clean_song_prepares_without_warnings(prepared):
    assert prepared.warnings == ()
    assert prepared.ok


# ---- Cached features ------------------------------------------------------

def test_every_line_has_usable_cached_features(prepared):
    manifest = SongManifest.load(prepared.directory)
    for entry in manifest.lines:
        assert manifest.features_path(entry).is_file()
        features = manifest.load_features(entry)
        assert not features.is_silent
        assert features.onsets.size >= 2
        assert features.n_frames > 0
        assert features.duration == pytest.approx(entry.duration_ms / 1000.0, abs=0.05)


def test_prepared_features_score_the_stem_at_100(prepared, song, config):
    """Spec §9: the artist's own vocal, fed back in, must score ~100.

    This is the seam between prep and scoring. Slicing the stem with the
    manifest's own boundaries and scoring it against the manifest's own cached
    features exercises the exact path the game takes at runtime.
    """
    audio, _ = song
    manifest = SongManifest.load(prepared.directory)

    for entry in manifest.lines:
        lo = int(entry.start_ms / 1000.0 * SR)
        hi = int(entry.end_ms / 1000.0 * SR)
        result = score_line(audio[lo:hi], manifest.load_features(entry), SR, config)
        assert result.total == pytest.approx(100.0, abs=0.01), (
            f"line {entry.index} scored {result.total:.2f}"
        )
        assert result.label == "Perfect"


def test_silence_against_prepared_features_scores_zero(prepared, config):
    manifest = SongManifest.load(prepared.directory)
    entry = manifest.lines[0]
    quiet = synth.quiet_noise(entry.duration_ms / 1000.0, sr=SR)
    result = score_line(quiet, manifest.load_features(entry), SR, config)
    assert result.total == 0.0
    assert result.label == "Missed"


# ---- Feature-cache provenance ---------------------------------------------

def test_manifest_records_the_analysis_config(prepared, config):
    manifest = SongManifest.load(prepared.directory)
    assert manifest.feature_fingerprint == config.feature_fingerprint()
    assert manifest.feature_config["hop_length"] == config.hop_length
    manifest.check_config(config)  # must not raise


def test_stale_cache_is_rejected(prepared, config):
    """Changing the frame grid invalidates every cached npz."""
    manifest = SongManifest.load(prepared.directory)
    changed = config.evolve(hop_length=441)
    with pytest.raises(StaleFeatureCache, match="hop_length"):
        manifest.check_config(changed)


def test_retuning_scoring_weights_does_not_invalidate_the_cache(prepared, config):
    """Playtest knobs (spec §8.7) must not force a re-prep."""
    manifest = SongManifest.load(prepared.directory)
    retuned = config.evolve(
        timing_good_score=0.55, verse_curve_exponent=0.7, weight_timing=45.0
    )
    manifest.check_config(retuned)  # must not raise


# ---- Boundary backends ----------------------------------------------------

def test_energy_backend_recovers_boundaries_without_timestamps(
    stems_dir, song, tmp_path
):
    """Plain lyrics + vocal energy alone should still land on the lines."""
    _, lines = song
    lyrics = tmp_path / "plain.txt"
    lyrics.write_text("\n".join(l.text for l in lines) + "\n", encoding="utf-8")

    result = prep_song(
        audio=None,
        lyrics=lyrics,
        out_dir=tmp_path / "energy-song",
        title="Energy Song",
        stems_dir=stems_dir,
    )

    assert len(result.manifest.lines) == len(lines)
    for entry, truth in zip(result.manifest.lines, lines):
        assert entry.start_ms / 1000.0 == pytest.approx(truth.start, abs=0.15)
    # Guessed boundaries must announce themselves.
    assert any("guessed" in warning for warning in result.warnings)


def test_explicit_bounds_are_used_verbatim(stems_dir, song, tmp_path):
    _, lines = song
    lyrics = tmp_path / "plain.txt"
    lyrics.write_text("\n".join(l.text for l in lines) + "\n", encoding="utf-8")

    bounds = [
        {"start_ms": int(l.start * 1000), "end_ms": int(l.end * 1000)} for l in lines
    ]
    bounds_path = tmp_path / "bounds.json"
    bounds_path.write_text(json.dumps(bounds), encoding="utf-8")

    result = prep_song(
        audio=None,
        lyrics=lyrics,
        out_dir=tmp_path / "bounds-song",
        title="Bounds Song",
        stems_dir=stems_dir,
        align="bounds",
        bounds_path=bounds_path,
    )
    assert [(l.start_ms, l.end_ms) for l in result.manifest.lines] == [
        (b["start_ms"], b["end_ms"]) for b in bounds
    ]


def test_bounds_count_mismatch_is_rejected(stems_dir, song, tmp_path):
    _, lines = song
    lyrics = tmp_path / "plain.txt"
    lyrics.write_text("\n".join(l.text for l in lines) + "\n", encoding="utf-8")

    bounds_path = tmp_path / "bounds.json"
    bounds_path.write_text(json.dumps([{"start_ms": 0, "end_ms": 1000}]), encoding="utf-8")

    with pytest.raises(ValueError, match="1 boundaries but the lyrics have 4"):
        prep_song(
            audio=None,
            lyrics=lyrics,
            out_dir=tmp_path / "bad-bounds",
            title="Bad",
            stems_dir=stems_dir,
            align="bounds",
            bounds_path=bounds_path,
        )


def test_lrc_backend_requires_timestamps(stems_dir, tmp_path):
    lyrics = tmp_path / "plain.txt"
    lyrics.write_text("one\ntwo\n", encoding="utf-8")
    with pytest.raises(ValueError, match="needs synced lyrics"):
        prep_song(
            audio=None,
            lyrics=lyrics,
            out_dir=tmp_path / "no-timing",
            title="No Timing",
            stems_dir=stems_dir,
            align="lrc",
        )


def test_unknown_backend_is_rejected(stems_dir, lrc_path, tmp_path):
    with pytest.raises(ValueError, match="unknown align backend"):
        prep_song(
            audio=None,
            lyrics=lrc_path,
            out_dir=tmp_path / "bad-backend",
            title="Bad",
            stems_dir=stems_dir,
            align="magic",
        )


# ---- Quality warnings -----------------------------------------------------

def test_silent_reference_line_is_flagged(stems_dir, song, tmp_path):
    """A line pointing at silence can never be scored above 0 -- say so."""
    _, lines = song
    lyrics = tmp_path / "plain.txt"
    lyrics.write_text("\n".join(l.text for l in lines) + "\n", encoding="utf-8")

    # Point the last line at the trailing silence.
    bounds = [
        {"start_ms": int(l.start * 1000), "end_ms": int(l.end * 1000)} for l in lines[:-1]
    ]
    gap_start = int(lines[-2].end * 1000) + 100
    bounds.append({"start_ms": gap_start, "end_ms": gap_start + 700})

    bounds_path = tmp_path / "bounds.json"
    bounds_path.write_text(json.dumps(bounds), encoding="utf-8")

    result = prep_song(
        audio=None,
        lyrics=lyrics,
        out_dir=tmp_path / "silent-line",
        title="Silent Line",
        stems_dir=stems_dir,
        align="bounds",
        bounds_path=bounds_path,
    )
    assert any("no vocal energy" in warning for warning in result.warnings)


def test_missing_stems_are_reported(tmp_path, lrc_path):
    with pytest.raises(FileNotFoundError, match="vocals.wav"):
        prep_song(
            audio=None,
            lyrics=lrc_path,
            out_dir=tmp_path / "song",
            title="Song",
            stems_dir=tmp_path / "empty",
        )


def test_no_audio_and_no_stems_is_an_error(tmp_path, lrc_path):
    with pytest.raises(ValueError, match="no audio file given"):
        prep_song(
            audio=None, lyrics=lrc_path, out_dir=tmp_path / "song", title="Song"
        )


# ---- Re-running prep ------------------------------------------------------

def test_existing_stems_are_reused(prepared, lrc_path):
    """Re-prepping a song must not re-run separation."""

    def explode(command):  # pragma: no cover - must never be called
        raise AssertionError("demucs was invoked despite stems being present")

    result = prep_song(
        audio="ignored.wav",
        lyrics=lrc_path,
        out_dir=prepared.directory,
        title="Test Song",
        runner=explode,
    )
    assert len(result.manifest.lines) == len(prepared.manifest.lines)


# ---- Separation wrapper ---------------------------------------------------

def test_separate_moves_demucs_output_into_place(tmp_path):
    source = tmp_path / "track.wav"
    sf.write(source, np.zeros(SR, dtype=np.float64), SR)
    out = tmp_path / "song"

    def fake_demucs(command):
        # Mimic the layout `--filename "{stem}.{ext}"` produces.
        model_dir = out / "_demucs" / "htdemucs"
        model_dir.mkdir(parents=True, exist_ok=True)
        sf.write(model_dir / "vocals.wav", np.zeros(SR), SR)
        sf.write(model_dir / "no_vocals.wav", np.zeros(SR), SR)
        return 0

    stems = separate(source, out, runner=fake_demucs)
    assert stems.vocals == out / "vocals.wav"
    assert stems.instrumental == out / "instrumental.wav"
    assert stems.vocals.is_file() and stems.instrumental.is_file()
    assert not (out / "_demucs").exists()  # scratch space cleaned up


def test_separate_reports_a_failed_demucs(tmp_path):
    source = tmp_path / "track.wav"
    sf.write(source, np.zeros(SR, dtype=np.float64), SR)

    with pytest.raises(DemucsNotAvailable, match="pip install demucs"):
        separate(source, tmp_path / "song", runner=lambda command: 1)


def test_separate_rejects_missing_input(tmp_path):
    with pytest.raises(FileNotFoundError):
        separate(tmp_path / "nope.wav", tmp_path / "song", runner=lambda c: 0)
