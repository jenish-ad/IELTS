# parakeet: transcription with word timestamps

Transcribes a recording with NVIDIA's
[Parakeet TDT 0.6B v2](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2), English, punctuated and capitalized.
The server runs it on every pronunciation analysis and hands its transcript to `ml/phonemes`, which uses it in
place of its own Wav2Vec2 transcription; the web client shows it. `POST /api/parakeet/transcribe` also gives it
alone.

It runs the [ONNX export](https://huggingface.co/istupakov/parakeet-tdt-0.6b-v2-onnx) of the model with
[onnx-asr](https://github.com/istupakov/onnx-asr) on ONNX Runtime: no NeMo and no torch, so it imports in under a
second and loads in about 4 s once downloaded (about 2.5 GB, on first use, into `$HF_HOME`).

## Use

```python
import parakeet

parakeet.load_models(device="auto")     # optional: analyze() loads on first use
result = parakeet.analyze(waveform)     # 16 kHz mono float32
result["text"]    # "Hello, I am a developer."
result["words"]   # [{"word": "Hello,", "start": 0.64, "end": 1.52, "confidence": 0.98}, ...]
```

| Field | Meaning |
|---|---|
| `text` | the transcript, punctuated and capitalized |
| `words` | `word` (with its punctuation, as in `text`), `start` / `end` in seconds, `confidence` 0-1 |
| `duration` | seconds of audio |
| `model` | the onnx-asr model name |

Timestamps sit on an 80 ms grid (one encoder frame): fine for pauses and speech rate, too coarse for single
sounds.

## How it works

- **Long recordings are cut** (`chunks.py`): up to 25 s goes through in one pass; beyond, the recording is cut
  every 12-25 s at its quietest 100 ms, so no word is split. In one pass a 2-minute recording took 12 s on CPU
  and its transcript fell apart; cut, a 64 s recording takes about 4 s. Silero VAD was tried for the cuts and
  rejected: it split at every short pause and dropped quiet words.
- **Word pieces become words** (`words.py`): a SentencePiece token starting with a space starts a word;
  `confidence` is the geometric mean of the pieces' probabilities.

## Settings

| Variable | Default | |
|---|---|---|
| `PARAKEET_MODEL` | `nemo-parakeet-tdt-0.6b-v2` | any onnx-asr model name, e.g. `nemo-parakeet-tdt-0.6b-v3` (multilingual) or `nemo-parakeet-ctc-0.6b` (no punctuation, closer to what was said) |

The device comes from the server's `DEVICE`. GPU needs the `onnxruntime-gpu` package in place of `onnxruntime`;
without it the model runs on CPU whatever `DEVICE` says, with a warning.

The `int8` export is not used: on the test recording it returned an empty transcript.

## Tests

```
uv run pytest                              # no model needed
PARAKEET_MODEL_TESTS=1 uv run pytest       # also transcribes tests/assets/developer1.flac
```
