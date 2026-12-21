# fluency: pauses, fillers, speed and repetitions

Measures the fluency of one spoken answer (the "fluency" half of IELTS Fluency and Coherence) and scores
it 0-1. It needs two inputs: the recording, and Parakeet's words with their timestamps. Coherence (linking
words, staying on topic) is left to the `language` module, which reads the transcript.

There is no trained model: the measures are signal processing and the CMU Pronouncing Dictionary, and the
score is a weighted average of fixed anchors (see "Score"). Nothing to download.

## Use

```python
import fluency

result = fluency.analyze(waveform, parakeet_result["words"], part=2)  # 16 kHz mono float32; part 1, 2, 3 or None
result["score"]                         # 0.55
result["subscores"]["mean_length_of_run"]  # 0.38
result["pauses"][0]                     # {"start": 3.21, "end": 3.55, "duration": 0.34, "kind": "mid_clause",
                                        #  "long": False, "after": "with"}
```

| Field | Meaning |
|---|---|
| `score` | 0-1, the weighted sub-scores; `None` when there is no speech |
| `reliable` | False under 15 s or 30 words: rates per minute from so little speech are noisy |
| `subscores` | every scored feature mapped to 0-1, 1 = fluent |
| `features` | the raw measures below, plus `speech_rate`, `boundary_pauses_per_minute`, `word_count`, `syllable_count`, `answer_seconds`, `speaking_seconds` |
| `pauses` | silences of 0.25 s or more between words: `start`, `end`, `duration`, `kind` (`boundary` / `mid_clause`), `long` (1 s or more), `after` (the word before) |
| `fillers` | "um", "uh" ... as transcribed: `word`, `start` |
| `repetitions` | repeated words or phrases ("I I", "I think I think"): `text`, `start`, `end` |
| `warnings` | limits of the result, for the person reading it |

## How it measures

- **Pauses come from the audio, not from word timestamps.** Parakeet's word ends run into the next
  word (75% of word gaps were exactly 0 s on a sample answer), so `acoustics.py` measures the energy every
  10 ms and finds silences against a threshold set from the recording's own noise floor and speech level.
  The words' start times only say which two words a pause sits between.
- **Mid-clause or boundary.** A pause after a word ending in `, . ? ! ; :`, or before a word that starts
  a clause (`and`, `but`, `because`, `which` ...), is a natural break. Any other pause interrupts a clause:
  a hesitation. Only these count against the score; boundary pauses are reported but not scored.
- **Fillers from the transcript.** Parakeet writes most "uh" and "um" (4 to 20 a minute per candidate in
  the IELTS answers). Finding them in the audio instead was tried (long, steady, voiced stretches) and
  dropped: it fired near ordinary words almost as often as near fillers.
- **Syllables, not words.** Rates are in syllables, so longer words do not read as slower speech.
  Counts come from CMUdict (vowels with a stress digit); numbers are counted as spoken ("27": 4); unknown
  words are guessed from their vowel groups.
- **Runs** are the stretches of words between pauses and fillers.

Not measured: drawn-out words ("sooo"), which need word boundaries finer than Parakeet's 80 ms grid,
and self-corrections that are not exact repeats ("I go- I went").

## Score

Each feature becomes a sub-score: 0 at one anchor, 1 at the other, linear between, clamped outside. The
score is the weighted mean (`scoring.py`):

| Feature | 0 at | 1 at | Weight | ρ with band |
|---|---|---|---|---|
| `mean_length_of_run` (syllables) | 4 | 12 | 0.25 | 0.54 |
| `repetitions_per_100_words` | 3 | 0 | 0.15 | −0.50 |
| `articulation_rate` (syllables/s, pauses left out) | 3.0 | 5.0 | 0.15 | 0.32 |
| `mid_clause_pauses_per_minute` | 15 | 3 | 0.15 | −0.29 |
| `pause_ratio` (pause time / answer time) | 0.25 | 0.10 | 0.10 | −0.41 |
| `long_pauses_per_minute` (1 s or more) | 2 | 0 | 0.10 | −0.36 |
| `fillers_per_minute` | 15 | 4 | 0.10 | −0.31 |
| `part2_coverage`, Part 2 only (share of the 2 minutes spoken) | 0.4 | 0.9 | 0.05, the rest scaled by 0.95 | 0.18 |

Fast speech is never penalised. Some fillers are normal, so their sub-score only falls above 4 a minute.

**Calibration.** The anchors started from second-language fluency research and were then adjusted on the
band-labelled IELTS answers in `datasets/speaking/` (73 candidates, 1,027 answers of 8 s or more; a
candidate's value is the length-weighted mean over their answers). ρ is the Spearman correlation of the raw
feature with the band, over candidates. The weights follow those correlations. Median score per band:

| Band | 5.5 | 6.0 | 6.5 | 7.0 | 7.5 | 8.0 | 8.5 |
|---|---|---|---|---|---|---|---|
| Candidates | 4 | 23 | 31 | 7 | 5 | 2 | 1 |
| Score | 0.40 | 0.43 | 0.51 | 0.71 | 0.81 | 0.69 | 0.73 |

Spearman ρ of the score with the band: 0.59 (0.52 with the first-estimate anchors). This is measured on the
same candidates the anchors were adjusted on, so expect less on new speakers. Bands 8.0 and 8.5 have three
candidates between them, and nothing is below 5.5, so the top and bottom of the scale are barely checked.
The score is not an IELTS band: no mapping to bands exists yet.

## Calibrate

```
# 1. Parakeet words for every answer clip (runs in the parakeet environment; resumable, about an hour on CPU)
cd ../parakeet
uv run python ../fluency/training/transcribe_clips.py --root ../../datasets/speaking \
    --out ../../data/fluency/transcripts.jsonl
# 2. features, per-band medians and correlations with the band
cd ../fluency
uv run python training/calibrate.py --transcripts ../../data/fluency/transcripts.jsonl \
    --audio-root ../../datasets/speaking --out ../../data/fluency/calibration
```

## Tests

`uv run pytest`: synthetic audio and Parakeet-style word timings, no model needed.
