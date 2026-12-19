"""Public entry points of the module: :func:`load_models` and :func:`analyze`.

:func:`analyze` wraps the two assessment paths of the library and gives them one result
shape, so that a caller never has to know which path ran:

- with ``expected_text``, the read-sentence path (:func:`phonemes.speech.compare_audio_with_text`);
- without it, the free-speech path (:func:`phonemes.free.assess`).

Field names follow OpenPronounce's ``docs/reference.md`` where they apply.
"""

import logging

import numpy as np

from . import free, g2p, gop, phones, scorer, speech
from .device import set_device
from .languages import DEFAULT_LANGUAGE, get_language

logger = logging.getLogger(__name__)

SAMPLING_RATE = 16000
_loaded = False


def load_models(device=None, transcription=True):
    """Load every model once: the two Wav2Vec2 checkpoints, the word models and both scorers.

    ``device`` is ``"cpu"``, ``"cuda"``, ``"cuda:1"``, ``"mps"`` or ``None`` / ``"auto"``
    (CUDA when available). The Wav2Vec2 checkpoints are downloaded from the Hugging Face Hub
    on first use (about 2.4 GB, kept in ``$HF_HOME``). Without this call they load on the
    first :func:`analyze`.

    ``transcription=False`` leaves out the Wav2Vec2 word recognizer (about 1.2 GB): for a caller
    that always gives :func:`analyze` a ``transcript``.
    """
    global _loaded
    set_device(device)
    lang = DEFAULT_LANGUAGE
    if transcription:
        speech._load_models(get_language(lang).asr_model)
    phones._load_model()
    phones.phone_vocab()
    gop.load_model(lang)
    gop.load_missing_model(lang)
    scorer.load_scorer(lang)
    scorer.load_scorer(lang, "free_scorer")
    g2p.phones_by_word("hello", lang)  # reads the lexicon
    _loaded = True
    logger.info("phoneme models loaded")


def models_loaded():
    """True once :func:`load_models` has run."""
    return _loaded


def analyze(waveform, expected_text=None, transcript=None):
    """Assess the pronunciation of a 16 kHz mono waveform.

    With ``expected_text`` (the sentence the speaker read) the read-sentence path runs; without
    it (``None`` or blank), the free-speech path.

    ``transcript`` is what another recognizer (e.g. Parakeet) heard: ``{"text": str, "words":
    [{"word", "start", "end"}]}``, times in seconds. When given, the Wav2Vec2 word recognizer
    is not used: free speech is assessed against these words, and a read sentence's
    ``transcribe`` and ``word_error_rate`` come from ``text``.

    Returns a JSON-serializable dict:

    - ``mode``: ``"read"`` or ``"free"``; ``expected_text``: the sentence, ``None`` in free mode;
    - ``score`` and ``scores`` (``total``, ``accuracy``, ``fluency``, ``prosodic``, 0-100);
      ``scores`` is ``None`` when nothing could be scored;
    - ``transcribe``: what the word recognizer heard; ``language``; ``duration`` (seconds);
    - ``words``: every word with ``word``, ``position``, ``start`` / ``end`` (seconds, ``None``
      when unknown), ``expected`` and ``heard`` (IPA), ``confidence`` (probability that the
      word is wrong), ``mispronounced`` (read mode), ``unclear`` (free mode), ``missing``,
      ``guessed`` and ``phones`` (``expected``, ``heard``, ``confidence``, ``start``, ``end``);
    - ``words_with_errors`` (read mode) and ``unclear_words`` (free mode);
    - read mode only: ``extra``, ``alignment``, ``phoneme_error_rate``, ``word_error_rate``;
    - free mode only: ``segments``, ``speech_duration``;
    - ``audio_quality``, ``reliable`` and ``reasons``: when ``reliable`` is false the scores
      are still returned, but should not be shown to a learner as they are.
    """
    waveform = np.asarray(waveform, dtype=np.float32)
    if waveform.ndim != 1:
        raise ValueError(f"expected a mono waveform (1-D array), got shape {waveform.shape}")
    if expected_text is not None and expected_text.strip():
        return _read(waveform, expected_text.strip(), transcript)
    return _free(waveform, transcript)


def _read(waveform, text, transcript=None):
    given = transcript["text"] if transcript is not None else None
    result = speech.compare_audio_with_text(waveform, text, SAMPLING_RATE, prosody=False, transcript=given)
    differences = result["differences"]
    if "words" in differences:
        words = [_read_word(report) for report in differences["words"]]
    else:
        words = _rule_words(text, differences["errors"])
    return {
        "mode": "read",
        "expected_text": text,
        "score": result["score"],
        "scores": result["scores"],
        "transcribe": result["transcribe"] or "",
        "language": result["language"],
        "duration": result["audio_quality"]["duration"],
        "words": words,
        "words_with_errors": list(differences["words_with_errors"]),
        "unclear_words": [],
        "extra": differences.get("extra", []),
        "alignment": differences.get("alignment"),
        "phoneme_error_rate": differences["phoneme_error_rate"],
        "word_error_rate": differences["word_error_rate"],
        "segments": [],
        "speech_duration": None,
        "audio_quality": result["audio_quality"],
        "reliable": result["reliable"],
        "reasons": result["reasons"],
    }


def _read_word(report):
    """A word report of the forced-alignment path (:func:`phonemes.phones.compare_phones`)."""
    return {
        "word": report["word"],
        "position": report["position"],
        "start": report["start"],
        "end": report["end"],
        "expected": "".join(report["expected"]),
        "heard": "".join(report["actual"]),
        "confidence": report["confidence"],
        "mispronounced": bool(report["mispronounced"]),
        "unclear": False,
        "missing": bool(report.get("missing", False)),
        "guessed": bool(report.get("guessed", False)),
        "phones": [dict(phone) for phone in report["phones"]],
    }


def _rule_words(text, errors):
    """Every word of ``text`` from the rule path, used when the recording is too short to be force-aligned."""
    by_position = {error["position"]: error for error in errors}
    words, groups = phones.get_expected_phones(text)
    out = []
    for position, (word, group) in enumerate(zip(words, groups)):
        if not group:
            continue
        error = by_position.get(position)
        expected = "".join(group)
        out.append({
            "word": word,
            "position": position,
            "start": None,
            "end": None,
            "expected": expected,
            "heard": error["actual"] if error else expected,
            "confidence": error["confidence"] if error else 0.0,
            "mispronounced": error is not None,
            "unclear": False,
            "missing": False,
            "guessed": g2p.is_guessed(word),
            "phones": [{"expected": p["expected"], "heard": p["heard"], "confidence": p["confidence"],
                        "start": None, "end": None} for p in (error["phones"] if error else [])],
        })
    return out


def _free(waveform, transcript=None):
    words = transcript["words"] if transcript is not None else None
    result = free.assess(waveform, SAMPLING_RATE, words=words)
    words = [{
        "word": word["word"],
        "position": position,
        "start": word["start"],
        "end": word["end"],
        "expected": word["expected"],
        "heard": word["heard"],
        "confidence": word["confidence"],
        "mispronounced": False,
        "unclear": bool(word["unclear"]),
        "missing": False,
        "guessed": False,
        "phones": [],
    } for position, word in enumerate(result["words"])]
    return {
        "mode": "free",
        "expected_text": None,
        "score": result["score"],
        "scores": result["scores"],
        "transcribe": result["transcribe"],
        "language": result["language"],
        "duration": result["duration"],
        "words": words,
        "words_with_errors": [],
        "unclear_words": list(result["unclear_words"]),
        "extra": [],
        "alignment": None,
        "phoneme_error_rate": None,
        "word_error_rate": None,
        "segments": result["segments"],
        "speech_duration": result["speech_duration"],
        "audio_quality": result["audio_quality"],
        "reliable": result["reliable"],
        "reasons": result["reasons"],
    }
