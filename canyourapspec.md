# Can You Rap — Technical Specification

## 1. Overview

**Can You Rap** is a game that scores how accurately a player raps along to a song. The player records themselves rapping a verse in real time while the song plays. The system compares the player's vocal against the original artist's vocal and produces a score from **0 to 100**, based on how closely the player mimics the artist.

The core design principle: **the reference is the artist's isolated vocal stem, not the full song mix.** All comparisons (timing, tone, loudness) are made against that stem.

Scoring is **per-line**, with live feedback shown after each line (karaoke-style), plus a final aggregate score for the verse.

---

## 2. Core User Flow

1. Player selects a song/verse (from a prepared library — see §7).
2. App plays the instrumental (or full song at reduced vocal volume) with synced lyrics displayed line by line.
3. Player raps along; the app records their microphone input continuously.
4. After each line completes, the app scores that line and displays instant feedback (score + visual indicator, e.g., "Perfect / Good / Off-beat / Missed").
5. At the end of the verse, the app shows:
   - Final score (0–100)
   - Per-line breakdown
   - Component breakdown (Timing / Tone / Loudness)

---

## 3. Song Preparation Pipeline (offline, per song)

Each song in the library must be pre-processed once before it is playable:

1. **Vocal separation**: Run the original track through **Demucs** (htdemucs model) to produce:
   - `vocals.wav` — the reference vocal stem
   - `instrumental.wav` — playback track for the game
2. **Line segmentation**: Define line boundaries as timestamps. Options:
   - Use synced lyrics (LRC format) if available
   - Otherwise, force-align lyrics to `vocals.wav` using a forced aligner (e.g., WhisperX or Montreal Forced Aligner) to get per-line start/end times
3. **Reference feature extraction** (per line, computed once and cached as JSON/npz):
   - Onset times (syllable-level onsets from the vocal stem)
   - Pitch contour (pYIN or CREPE, 10ms hop)
   - MFCCs (13 coefficients, 10ms hop)
   - Loudness envelope (RMS, 50ms windows, normalized)

**Song manifest format** (`song.json`):

```json
{
  "title": "...",
  "artist": "...",
  "bpm": 92,
  "instrumental": "instrumental.wav",
  "lines": [
    {
      "index": 0,
      "text": "First line of lyrics here",
      "start_ms": 15230,
      "end_ms": 18740,
      "features": "line_0_features.npz"
    }
  ]
}
```

---

## 4. Real-Time Capture

- Record mic input at 44.1 kHz mono, 16-bit minimum.
- Timestamp the recording against song playback position (critical — use the audio clock, not wall clock, to avoid drift).
- Apply a global **latency calibration** step on first run: play a click, have the user clap/tap, measure round-trip latency, store the offset, and apply it to all recorded audio timestamps.
- Slice the recording into per-line chunks using the manifest's `start_ms`/`end_ms` (with ±500ms padding to catch early/late entries).

---

## 5. Scoring Algorithm

Each line gets a **line score (0–100)** computed from three weighted components:

| Component | Weight | What it measures |
|-----------|--------|------------------|
| Timing    | 50%    | Onset accuracy vs. the artist's onsets |
| Tone      | 30%    | Pitch contour shape + delivery/timbre similarity |
| Loudness  | 20%    | Dynamics envelope match (relative, not absolute) |

### 5.1 Timing (50 pts)

1. Detect onsets in the player's line chunk (spectral flux onset detection, e.g., `librosa.onset.onset_detect` with backtracking).
2. Align player onsets to reference onsets using **Dynamic Time Warping** constrained to a ±400ms window (prevents pathological alignments).
3. For each matched onset pair, compute deviation in ms and score it:
   - ≤ 50ms → 1.0 (perfect)
   - 50–150ms → linear falloff 1.0 → 0.4
   - 150–300ms → linear falloff 0.4 → 0.0
   - > 300ms or unmatched reference onset → 0.0 (missed)
4. Timing score = mean of onset scores × 50.
5. **Silence penalty**: if the player produced no detectable vocal energy during the line, the entire line scores 0 (all components).

### 5.2 Tone (30 pts)

Two sub-components, averaged:

**a) Pitch contour shape (prosody)**
- Extract player pitch contour (pYIN; CREPE if GPU available).
- **Normalize both contours**: subtract each contour's median pitch (in semitones). This removes register differences — a player with a deeper/higher voice than the artist must not be penalized.
- DTW-align the normalized contours; score = `max(0, 1 − mean_semitone_deviation / 4)`.
- Unvoiced frames (rap has many) are excluded from the comparison; if fewer than 20% of frames are voiced in the reference, weight this sub-component down and rely more on (b).

**b) Delivery/timbre (MFCC similarity)**
- Compute MFCCs for both, mean-and-variance normalize per recording (removes mic coloration).
- DTW-align and compute mean cosine similarity across aligned frames.
- Score = rescaled cosine similarity (map [0.5, 0.95] → [0, 1], clamp).

Tone score = mean(a, b) × 30.

### 5.3 Loudness (20 pts)

- Compute RMS envelope for both (50ms windows).
- **Peak-normalize both recordings first** — absolute volume is meaningless (mic gain, distance). Only the *shape* of dynamics is scored.
- Align envelopes on the DTW path from timing, then compute Pearson correlation between the envelopes.
- Score = `max(0, correlation)` × 20.
- This rewards getting louder/quieter where the artist does, and penalizes flat delivery or misplaced emphasis — which is the correct interpretation of "too loud / too quiet relative to the song."

### 5.4 Final Score

- **Line score** = Timing + Tone + Loudness (0–100).
- **Verse score** = duration-weighted mean of line scores (longer lines count more).
- Apply a gentle curve to the verse score to make the game feel fair: `final = 100 × (raw/100)^0.85` (slightly lifts mid-range scores; tune during playtesting).

### 5.5 Feedback Tiers (per line)

| Line score | Label |
|------------|-------|
| 90–100 | Perfect |
| 75–89  | Great |
| 55–74  | Good |
| 30–54  | Off-beat |
| 0–29   | Missed |

---

## 6. Architecture & Tech Stack

**Recommended: local-first desktop/web app, Python backend for DSP.**

- **Frontend**: web app (React) — displays synced lyrics, records mic via Web Audio API / MediaRecorder, shows live per-line feedback and final results.
- **Backend (local)**: Python (FastAPI) — receives per-line audio chunks over WebSocket, runs scoring, returns line scores in < 500ms.
  - Libraries: `librosa` (onsets, MFCC, RMS), `pyin` via librosa or `crepe`, `fastdtw` or `librosa.sequence.dtw`, `numpy`/`scipy`.
- **Prep pipeline**: Python CLI script — takes an audio file + lyrics, runs Demucs + alignment + feature extraction, emits the song folder (manifest + stems + cached features).

**Performance target**: per-line scoring must complete within 500ms of line end so feedback feels live. Cache all reference features at prep time; only the player's chunk is analyzed at runtime.

---

## 7. MVP Scope

**In scope for v1:**
- 2–3 pre-processed songs (manual prep acceptable)
- Latency calibration flow
- Per-line scoring with the algorithm in §5
- Live per-line feedback + final results screen
- Local single-player only

**Explicitly out of scope for v1:**
- Song upload / automatic prep by end users
- Multiplayer / leaderboards
- Mobile app
- Lyrics transcription accuracy scoring (words said vs. words expected)

---

## 8. Edge Cases & Requirements

1. **Latency**: all timing math must use calibrated, audio-clock-based timestamps. This is the #1 source of bogus scores — treat it as a first-class feature.
2. **Register differences**: pitch comparison must be median-normalized (§5.2a). Never compare absolute pitch.
3. **Mic differences**: loudness must be peak-normalized (§5.3); MFCCs must be per-recording normalized (§5.2b).
4. **Silence / no attempt**: a silent line scores 0 (§5.1) — the DTW must not "find" a match in noise.
5. **Background bleed**: the player's mic will pick up the instrumental playback. Apply a simple spectral gate or high-pass + energy threshold before onset detection; if scores look inflated, consider echo cancellation (browser `echoCancellation: true` constraint is usually sufficient).
6. **Early/late entries**: the ±500ms line padding (§4) must be searched by DTW so a slightly early entry is scored as a timing deviation, not a miss.
7. **Tuning**: all thresholds in §5 (onset windows, falloff ranges, curve exponent) should live in a single config file for playtest tuning.

---

## 9. Suggested Build Order

1. Prep pipeline CLI (Demucs → alignment → feature cache) — validate on one song.
2. Scoring module as a pure function: `score_line(player_chunk, reference_features) → LineScore` with unit tests using synthetic offsets (e.g., the reference vocal shifted by 100ms should score high timing but not perfect).
3. Latency calibration + recording capture.
4. Frontend game loop (lyrics display, per-line feedback).
5. Results screen + verse aggregation.
6. Playtest and tune config.

**Key validation test**: feeding the artist's own vocal stem back in as the "player" must score ≈100. Feeding silence must score 0. Feeding the stem shifted +200ms should lose most timing points but keep tone/loudness high. These three tests define correctness.
