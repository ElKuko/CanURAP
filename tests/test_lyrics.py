"""LRC / plain-text lyric parsing (spec §3.2)."""

from __future__ import annotations

import pytest

from canyourap.prep import load_lyrics, parse_lrc, parse_plain


def test_parses_timestamps_and_text():
    lyrics = parse_lrc("[00:12.34] first line\n[01:05.00] second line\n")
    assert [l.text for l in lyrics.lines] == ["first line", "second line"]
    assert [l.start_ms for l in lyrics.lines] == [12_340, 65_000]
    assert lyrics.is_timed


@pytest.mark.parametrize(
    "stamp, expected_ms",
    [
        ("[00:01]", 1_000),
        ("[00:01.5]", 1_500),  # tenths
        ("[00:01.50]", 1_500),  # centiseconds
        ("[00:01.500]", 1_500),  # milliseconds
        ("[00:01.05]", 1_050),
        ("[00:01:50]", 1_500),  # colon-separated fraction
        ("[02:03.25]", 123_250),
    ],
)
def test_timestamp_precision_variants(stamp, expected_ms):
    """A one-digit fraction is tenths, not hundredths."""
    lyrics = parse_lrc(f"{stamp} words")
    assert lyrics.lines[0].start_ms == expected_ms


def test_metadata_is_captured_and_not_treated_as_lyrics():
    lyrics = parse_lrc("[ar:Some Artist]\n[ti:A Title]\n[00:01.00] real line\n")
    assert lyrics.metadata["ar"] == "Some Artist"
    assert lyrics.metadata["ti"] == "A Title"
    assert [l.text for l in lyrics.lines] == ["real line"]


def test_repeated_timestamps_expand_to_multiple_lines():
    """`[00:10][00:40] hook` means the hook is sung twice."""
    lyrics = parse_lrc("[00:10.00][00:40.00] hook line\n")
    assert [l.start_ms for l in lyrics.lines] == [10_000, 40_000]
    assert all(l.text == "hook line" for l in lyrics.lines)


def test_offset_tag_shifts_timestamps():
    lyrics = parse_lrc("[offset:250]\n[00:10.00] line\n")
    assert lyrics.lines[0].start_ms == 9_750


def test_offset_never_produces_negative_times():
    lyrics = parse_lrc("[offset:5000]\n[00:01.00] line\n")
    assert lyrics.lines[0].start_ms == 0


def test_lines_are_returned_in_time_order():
    lyrics = parse_lrc("[00:30.00] later\n[00:10.00] earlier\n")
    assert [l.text for l in lyrics.lines] == ["earlier", "later"]


def test_timestamp_only_lines_are_dropped():
    """Bare timestamps mark instrumental breaks, not lyrics."""
    lyrics = parse_lrc("[00:10.00]\n[00:20.00] actual words\n")
    assert [l.text for l in lyrics.lines] == ["actual words"]


def test_plain_text_has_no_timing():
    lyrics = parse_plain("first\n\n  second  \n")
    assert [l.text for l in lyrics.lines] == ["first", "second"]
    assert not lyrics.is_timed
    assert all(l.start_ms is None for l in lyrics.lines)


def test_load_dispatches_on_extension(tmp_path):
    lrc = tmp_path / "song.lrc"
    lrc.write_text("[00:02.00] timed line\n", encoding="utf-8")
    assert load_lyrics(lrc).is_timed

    txt = tmp_path / "song.txt"
    txt.write_text("untimed line\n", encoding="utf-8")
    assert not load_lyrics(txt).is_timed


def test_load_rejects_empty_lyrics(tmp_path):
    empty = tmp_path / "song.txt"
    empty.write_text("\n\n", encoding="utf-8")
    with pytest.raises(ValueError, match="no lyric lines"):
        load_lyrics(empty)


def test_load_rejects_lrc_without_timestamps(tmp_path):
    """A .lrc with no parseable stamps is a mislabelled text file."""
    path = tmp_path / "song.lrc"
    path.write_text("just some words\nand more\n", encoding="utf-8")
    with pytest.raises(ValueError, match="no timed lyric lines"):
        load_lyrics(path)
