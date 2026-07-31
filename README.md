# Can You Rap

A game that scores how accurately you rap along to a song. You rap a verse while
the instrumental plays; the app compares your vocal to the **artist's isolated
vocal stem** and scores each line 0–100 on timing, tone and loudness.

Built to [`canyourapspec.md`](canyourapspec.md) — section references below point
into that spec.

## Status

Steps 1 and 2 of the spec's build order (§9) are done: the offline prep pipeline
and the scoring engine. There is no game yet — no recording, no UI.

| Build step (§9) | State |
|---|---|
| 1. **Prep pipeline CLI** (Demucs → boundaries → feature cache) | **done** |
| 2. **Scoring module + unit tests** | **done** |
| 3. Latency calibration + recording capture | not started |
| 4. Frontend game loop | not started |
| 5. Results screen + verse aggregation | aggregation done (`score_verse`), UI not started |
| 6. Playtest and tune config | not started |

## Install and run

```bash
pip install -r requirements.txt
python3 -m pytest          # 158 tests, ~17s
python3 scripts/bench_scoring.py
```

## Building your song library

There is no upload page and no server. **A song library is a folder on your
disk**, and you build it by running the prep CLI once per song — spec §7 puts
end-user song upload explicitly out of scope for v1.

For each song you need two inputs you supply yourself:

1. **The audio file** — `.mp3`, `.wav`, `.flac`. The original mixed track.
2. **The lyrics** — ideally a synced `.lrc` file (timestamps per line). Plain
   `.txt` works, but then line boundaries have to be guessed; see below.

```bash
pip install demucs        # one-time, pulls in torch (~2 GB)

python3 -m canyourap.prep \
    --audio ~/Music/some-track.mp3 \
    --lyrics ~/Music/some-track.lrc \
    --out songs/some-track \
    --title "Some Track" --artist "Some Artist" --bpm 92
```

That writes a **self-contained song folder** — this is the unit the game loads:

```
songs/some-track/
  song.json               manifest: title, bpm, and every line's text + timing
  instrumental.wav        what the player hears
  vocals.wav              the reference stem (kept so you can re-prep)
  line_000_features.npz   cached reference analysis, one file per line
  line_001_features.npz
  ...
```

Do the same for 2–3 songs and that folder *is* your library. Point the game at
`songs/` when it exists.

Reading a prepared song back:

```python
from canyourap import score_line
from canyourap.prep import SongManifest

song = SongManifest.load("songs/some-track")
song.check_config()                      # refuses a cache built with other settings

line = song.lines[0]
print(line.text, line.start_ms, line.end_ms)
score = score_line(player_chunk, song.load_features(line), sr=44100)
```

**Note on what you prep.** Demucs extracts a vocal stem from a commercial
recording, so a song folder contains derived audio from a copyrighted track.
`songs/` and all audio types are in `.gitignore` — keep them local and off the
repo.

### Where line boundaries come from

This is the part that decides whether a prepared song is any good, and the three
backends are not equally trustworthy:

| `--align` | Needs | Quality |
|---|---|---|
| `lrc` | synced `.lrc` lyrics | **Best.** Real timestamps; ends trimmed back to where singing actually stops |
| `bounds` | a JSON file you write | Exact, and tedious. `[{"start_ms":..,"end_ms":..}, ...]`, one per line |
| `energy` | nothing | **Guessing.** Finds where singing happens, pairs regions with lyric lines in order |

`auto` (the default) picks `lrc` when the lyrics are timed and falls back to
`energy` when they are not. `energy` always emits a warning, because it knows
*that* someone sang, never *which words* — one missed region and every later
line is paired with the wrong lyric. On clean synthetic input it lands within
40 ms of truth; on a real stem with ad-libs and backing vocals, check it.

Spec §3.2 also allows a forced aligner (WhisperX/MFA) for untimed lyrics. That
is the right long-term fix for `energy` and is **not built** — the backend seam
is `_derive_bounds` in `canyourap/prep/pipeline.py`.

### Prep options worth knowing

```bash
--stems DIR       skip Demucs; use vocals.wav + instrumental.wav you already have
--align BACKEND   lrc | bounds | energy | auto
--bounds FILE     hand-authored line windows
--force           re-separate even if stems already exist
--threshold-db    vocal-activity threshold, default -40 dB relative to stem peak
--config FILE     ScoringConfig JSON to analyse with
```

Re-running prep on an existing folder reuses the stems, so retuning analysis
settings or fixing lyrics costs seconds rather than a full Demucs pass.

Prep prints a warning for any line the scorer will handle badly — a window with
no vocal energy (unscoreable, always 0), fewer than two onsets (timing becomes a
single sample), or overlapping windows. **Read them before playtesting a song.**

## Using it

```python
from canyourap import extract_features, score_line, score_verse

# Once per song, offline (spec §3.3) -- cache this to .npz.
reference = extract_features(artist_vocal_stem, sr=44100)

# Once per line, at runtime.
score = score_line(player_chunk, reference, sr=44100)
print(score.total, score.label)      # 87.3 'Great'
print(score.timing, score.tone, score.loudness)
print(score.detail["timing"]["global_offset_ms"])   # +42.0  -> slightly behind

verse = score_verse(line_scores)     # duration-weighted, curved (§5.4)
```

`score_line` also accepts pre-extracted `LineFeatures` instead of raw audio,
which is what the realtime path should use.

Every threshold lives in `ScoringConfig` (spec §8.7):

```python
from canyourap import ScoringConfig
ScoringConfig().save("scoring.json")            # dump defaults to tune
config = ScoringConfig.load("scoring.json")
```

## How scoring works

Line score = Timing (50) + Tone (30) + Loudness (20), per §5.

**Timing (§5.1)** runs in three stages rather than the single DTW the spec
describes — see [Deviations](#deviations-from-the-spec) for why:

1. Estimate the single global offset that best explains the player's onsets.
2. Decide onset correspondence on offset-corrected times, using an
   edit-distance DP that can skip on either side (so "you never rapped that
   syllable" is expressible, which plain DTW cannot say).
3. Score the **true** deviations, offset included, through the spec's piecewise
   curve: ≤50 ms → 1.0, 150 ms → 0.4, ≥300 ms → 0.0.

**Tone (§5.2)** is the mean of a pitch sub-score (contours median-normalised to
semitones, so vocal register cannot cost you points — §8.2) and a timbre
sub-score (CMVN'd MFCC cosine similarity, so mic coloration cannot — §8.3). When
the reference line is mostly unvoiced, pitch is progressively down-weighted and
timbre carries the component.

**Loudness (§5.3)** correlates the two RMS envelopes after peak-normalising both
(absolute level is meaningless) and warping the player onto the reference
timeline using the onset correspondence from timing. That warp is what lets a
uniformly-late-but-well-shaped take keep its loudness points.

A line with no vocal energy scores 0 outright (§5.1, §8.4).

## Validation

The three tests spec §9 calls definitive, plus the invariances §8 requires:

| Case | Result |
|---|---|
| Artist's stem scored against itself | **100.00** (timing 50, tone 30, loudness 20) |
| Silence | **0** |
| Room tone (mic on, nobody rapping) | **0** |
| Stem shifted +200 ms | timing **13.4**/50, tone **29.9**/30, loudness **20.0**/20 |
| Stem shifted +100 ms | timing **35.1**/50 — the curve's exact value |
| Stem shifted −150 ms | timing **20.0**/50 — the curve's exact value |
| Stem shifted +40 ms | timing **50.0**/50 (inside the perfect window) |
| Mic gain ×0.05 | **100.00** — unchanged |
| Transposed ±12 semitones | pitch sub-score **1.00** — unchanged |

Tests use synthetic "rap-like" audio (`tests/synth.py`): syllables with sharp
attacks, a harmonic body under a **fixed formant envelope**, and irregular
spacing. Both details matter — a 1/k harmonic stack entangles pitch and timbre
so register-invariance becomes untestable, and on a metronomic syllable grid a
take shifted by one period is genuinely indistinguishable from an on-time take,
so timing tests measure nothing.

## Deviations from the spec

Five, all deliberate:

**1. Timing alignment is two-stage (§5.1 step 2).** A literal "DTW the onsets
within ±400 ms" is exploitable in the wrong direction: for a take that is
uniformly 200 ms late, sliding the whole correspondence onto the *neighbouring*
syllables costs the DP far less than admitting every onset is late. Measured on
a real signal, the literal version scored a 200 ms-late take at **40.4/50
timing** and reported "missed 1 onset, nailed the other 15" — and the bad warp
dropped loudness to **3.2/20**. Estimating one global offset first, then scoring
true deviations, gives **13.4/50 timing and 20.0/20 loudness** for the same
audio, which is what §9 asks for. `test_uniformly_late_take_is_not_reindexed_onto_neighbouring_syllables`
locks this in.

The ±400 ms of §5.1 is therefore split: `onset_offset_search_ms` (400 ms, how
far global lateness is searched) and `onset_align_window_ms` (300 ms, maximum
residual for a correspondence — beyond it the score is 0 anyway).

**2. Timing scores recall only — syllable spam is free.** §5.1 step 4 averages
over *reference* onsets, so a player who doubles up on syllables still hits
every reference onset and keeps **>45/50 timing**. This is what the spec says,
so it is the default, but it is a live exploit for a competitive game.
`timing_precision_weight` (default `0.0` = spec behaviour) folds in the share of
player onsets that actually landed; at `1.0` timing becomes recall × precision.
The identity invariant holds at any value. Both behaviours are tested. **Worth a
decision before playtesting.**

**3. Loudness barely notices flat delivery.** §5.3 says the metric should
penalise "flat delivery or misplaced emphasis". At a 50 ms window it mostly
measures syllable articulation, not phrase dynamics: removing all emphasis from
a take costs only **0.61 of 20 points**. Widening `rms_window_ms` shifts the
measurement toward phrase-level dynamics — measured gap is 0.61 at 50 ms, 1.22
at 200 ms, 1.71 at 300 ms. Still modest; if emphasis should really matter,
this component needs a per-syllable peak comparison rather than a frame
correlation.

**4. pYIN ceiling lowered from C6 to C5.** §3.3 leaves the range open; C6 is
singing range and pYIN's cost scales with the candidate grid. C6 → C5 plus
coarser `pitch_resolution`/`pitch_n_thresholds` is a **~3× speedup** and moved
the voiced fraction by 0.006. All three are config knobs.

**5. Analysis runs at 22.05 kHz.** Capture stays at 44.1 kHz per §4; features
are extracted after resampling, since vocal content sits well under 11 kHz.
`test_extraction_is_resampling_invariant` checks the two agree.

## Performance

Spec §6 targets 500 ms per line. Reference features are cached at prep time, so
runtime cost is one player-chunk extraction plus alignment:

| Line length | Extract | Score | Total |
|---|---|---|---|
| 2.2 s | 286 ms | 5 ms | **291 ms** |
| 3.8 s | 481 ms | 8 ms | **490 ms** |
| 6.0 s | 747 ms | 16 ms | 763 ms — over |
| 8.4 s | 1013 ms | 33 ms | 1046 ms — over |

The budget holds for typical rap lines (2–4 s) and is missed on long ones.
Scoring itself is negligible; **pYIN is ~97% of the cost**. If long lines need to
fit, the levers in order of appeal are: extract pitch incrementally *during* the
line instead of after it ends, use CREPE on GPU (§5.2a already allows this), or
raise the pitch hop above 10 ms.

## Layout

```
canyourap/
  config.py      ScoringConfig - every tunable threshold (§8.7)
  types.py       LineFeatures, LineScore, VerseScore (+ npz caching)
  features.py    preprocessing, onsets, pitch, MFCC, RMS (§3.3)
  alignment.py   global offset, onset matching DP, DTW, time warp
  scoring.py     score_line / score_verse (§5)
  prep/          offline song preparation (§3)
    lyrics.py      LRC / plain-text parsing
    separate.py    Demucs wrapper (subprocess, so torch stays optional)
    segment.py     vocal-activity detection, line boundaries
    pipeline.py    orchestration -> song folder
    manifest.py    song.json read/write, feature-cache validation
    cli.py         python -m canyourap.prep
tests/
  synth.py       synthetic rap-like audio generator
scripts/
  bench_scoring.py
```

## Next

Step 3 of §9 — latency calibration and mic capture. Two things from prep feed
directly into it:

- **`pad_ms` in the manifest** (default 500, per §4/§8.6) is the padding the
  runtime should slice the player's mic with. The reference features are
  extracted from the *unpadded* line, so a padded player chunk is longer than
  its reference. The global offset search absorbs the shift, but the extra audio
  is unmodelled — worth checking once real captures exist.
- **Nothing here has met a human voice.** `onset_delta`, the silence thresholds,
  the `-40 dB` activity threshold and the MFCC cosine mapping are all tuned
  against synthetic audio. Expect to revisit them on the first real song.
