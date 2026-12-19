# language: vocabulary and grammar

Scores the vocabulary (IELTS Lexical Resource) and the grammar (Grammatical Range and Accuracy) of a spoken
answer, 0-10 each, from its transcript, with feedback and corrections. The server runs it on the Parakeet
transcript of every speaking-test answer; `POST /api/language/analyze` gives it for any transcript.

There is no local model: the transcript goes to [Google Gemini](https://ai.google.dev/gemini-api/docs), which
answers in JSON that follows `schema.Assessment`
([structured output](https://ai.google.dev/gemini-api/docs/structured-output)); the answer is validated before
it is returned. Nothing to download, but every call needs the network and an API key, and costs a little.

## Use

```python
import language

language.load_models(api_key="...")  # optional: analyze() sets up the client from $GEMINI_API_KEY on first use
result = language.analyze("I live in a very big city ...", question="Where do you live?")
result["vocabulary"]["score"]        # 6
result["grammar"]["corrections"]     # [{"original": "...", "suggestion": "...", "explanation": "..."}]
```

| Field | Meaning |
|---|---|
| `vocabulary`, `grammar` | `score` 0-10, `feedback` (two or three sentences to the candidate), `strengths` (phrases quoted from the transcript), `corrections` (at most five: `original`, `suggestion`, `explanation`) |
| `model` | the Gemini model that graded |

`analyze()` raises `ValueError` on an empty transcript or an answer that does not match the schema (a score
outside 0-10, invalid JSON), `NotConfiguredError` without an API key, and the `google.genai` errors when the
API fails.

## How it grades

The instructions are in `prompt.py`: the IELTS descriptors of the two criteria, and rules for speech. Fillers,
repetitions, self-corrections and punctuation are not penalised, and a word that looks like a transcription
error is ignored, because the input is Parakeet's transcript, not writing. Very short answers score lower: they
show little range. Temperature is 0.2, so the same answer gets nearly the same scores, but not always exactly.

The scores are an LLM's judgement, not a model trained on rated answers: treat them as guidance. A trained
scorer would go in `training/` and `src/language/weights/`, like `ml/phonemes`.

## Settings

| Variable | Default | |
|---|---|---|
| `GEMINI_API_KEY` | none | required; get one at https://aistudio.google.com/apikey |
| `GEMINI_MODEL` | `gemini-3.5-flash-lite` | any Gemini model that supports structured output |
| `GEMINI_TIMEOUT_SECONDS` | `60` | longest wait for an answer |

The server passes its own settings (from the root `.env`) to `load_models()`; the environment variables are the
fallback when the module is used on its own.

## Tests

```
uv run pytest                                                # no network needed
LANGUAGE_MODEL_TESTS=1 GEMINI_API_KEY=... uv run pytest      # also grades a sample answer with Gemini
```
