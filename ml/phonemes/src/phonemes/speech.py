# Ported from OpenPronounce (https://github.com/OpenPronounce/OpenPronounce).
# Copyright (c) 2025-2026 Jean-François Lépine. AGPL-3.0-or-later: see LICENSE and NOTICE.
"""Pronunciation assessment of a read sentence: transcription, phonemization, phone comparison and scoring.

Compared with OpenPronounce, the acoustic term (DTW between the learner's Wav2Vec2
embeddings and a synthesized native reading) and the phoneme DTW traces are left out: no
TTS is needed, and the scores learned from human ratings never read them.
"""

import logging
import re
from functools import cache

import librosa
import numpy as np
import torch
from rapidfuzz.distance import Levenshtein
from sklearn.preprocessing import MinMaxScaler

from . import audio, g2p, phones, scorer
from .device import get_device
from .languages import DEFAULT_LANGUAGE, get_language

logger = logging.getLogger(__name__)

SAMPLING_RATE = 16000

# Threshold above which a word is considered mispronounced:
# ratio of edited phonemes over the number of expected phonemes.
WORD_ERROR_THRESHOLD = 0.4


# ---------------------------------------------------------------------------
# Models (loaded lazily, once)
# ---------------------------------------------------------------------------

@cache
def _load_models(model_name):
    """Load a Wav2Vec2 processor and CTC model on first use (cached per checkpoint)."""
    from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

    logger.info("Loading %s", model_name)
    processor = Wav2Vec2Processor.from_pretrained(model_name)
    model_ctc = Wav2Vec2ForCTC.from_pretrained(model_name).to(get_device())
    model_ctc.eval()
    return processor, model_ctc


def _get_processor(lang=DEFAULT_LANGUAGE):
    return _load_models(get_language(lang).asr_model)[0]


def _get_model_ctc(lang=DEFAULT_LANGUAGE):
    return _load_models(get_language(lang).asr_model)[1]


# ---------------------------------------------------------------------------
# Transcription
# ---------------------------------------------------------------------------

def transcribe(audio_waveform, lang=DEFAULT_LANGUAGE):
    """Transcribe a 16 kHz waveform into text with the Wav2Vec2 CTC model of ``lang`` (upper-case text)."""
    processor = _get_processor(lang)
    inputs = processor(audio_waveform, sampling_rate=SAMPLING_RATE, return_tensors="pt", padding=True)
    with torch.no_grad():
        logits = _get_model_ctc(lang)(inputs.input_values.to(get_device())).logits
    predicted_ids = torch.argmax(logits, dim=-1).cpu()
    return processor.batch_decode(predicted_ids)[0]


def clean_transcription(text):
    """Lower-case, strip and keep only letters, apostrophes and single spaces."""
    text = text.lower().strip()
    text = re.sub(r"[^a-zA-Z' ]+", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


# ---------------------------------------------------------------------------
# Phonemization
# ---------------------------------------------------------------------------

_WORD_RE = re.compile(r"\b[\w']+\b")


def _words(text):
    """Split text into words, ignoring punctuation."""
    return _WORD_RE.findall(text)


def _phonemize_word(word, lang=DEFAULT_LANGUAGE):
    """Return the IPA of a single word as a one-item tuple (see :mod:`phonemes.g2p`).

    The word is lower-cased first: an upper-case sentence must not be spelled letter by letter.
    """
    _, groups = g2p.phones_by_word(word.lower(), lang)
    ipa = "".join(p for group in groups for p in group)
    return (ipa,) if ipa else ()


def get_phonemes(text, lang=DEFAULT_LANGUAGE):
    """Return the flat list of phonemes for ``text``."""
    return get_phonemes_with_word_mapping(text, lang)[0]


def get_phonemes_with_word_mapping(text, lang=DEFAULT_LANGUAGE):
    """Return ``(phonemes, phoneme_to_word)`` where ``phoneme_to_word[i]`` is the word phoneme ``i`` belongs to."""
    phonemes = []
    phoneme_to_word = {}
    for word in _words(text):
        for phoneme in _phonemize_word(word, lang):
            phoneme_to_word[len(phonemes)] = word
            phonemes.append(phoneme)
    return phonemes, phoneme_to_word


def compare_pronunciation(expected_phonemes, actual_phonemes):
    """Edit distance between two phoneme sequences."""
    return float(Levenshtein.distance(list(expected_phonemes), list(actual_phonemes)))


# ---------------------------------------------------------------------------
# Comparison
# ---------------------------------------------------------------------------

def _align_phoneme_indices(expected_phonemes, transcribed_phonemes):
    """Map every expected phoneme index to the set of transcribed phoneme indices it aligns with."""
    alignment_map = [set() for _ in range(len(expected_phonemes))]

    for tag, i1, i2, j1, j2 in Levenshtein.opcodes(expected_phonemes, transcribed_phonemes):
        if tag == "equal":
            for k, l in zip(range(i1, i2), range(j1, j2)):
                alignment_map[k].add(l)
        elif tag == "replace":
            # Spread the replaced range proportionally, so that "I'm" (3 phonemes)
            # can align with "I M" (4 phonemes) without mapping everything to everything.
            len_i, len_j = i2 - i1, j2 - j1
            for k in range(i1, i2):
                start_j = j1 + int((k - i1) * len_j / len_i)
                end_j = j1 + int((k - i1 + 1) * len_j / len_i)
                if start_j == end_j and len_j > 0:
                    alignment_map[k].add(min(start_j, j2 - 1))
                else:
                    alignment_map[k].update(range(start_j, end_j))
        elif tag == "insert":
            # Extra transcribed words ("hell no" for "hello") are attached to the
            # previous expected word so the feedback shows everything that was heard.
            k = i1 - 1 if i1 > 0 else i1
            if k < len(alignment_map):
                alignment_map[k].update(range(j1, j2))
        # "delete" (missing expected phonemes) produces no mapping.

    return alignment_map


def compare_transcriptions(transcription, text_reference, lang=DEFAULT_LANGUAGE):
    """Compare an automatic transcription with the expected text, word by word.

    Returns a JSON-serializable dict with distances, per-word errors and feedback.
    """
    transcription_clean = transcription.lower().strip()
    reference_clean = text_reference.lower().strip()

    word_distance = Levenshtein.distance(transcription_clean, reference_clean)

    expected_phonemes, _ = get_phonemes_with_word_mapping(text_reference, lang)
    transcribed_phonemes, transcribed_map = get_phonemes_with_word_mapping(transcription_clean, lang)

    alignment_map = _align_phoneme_indices(expected_phonemes, transcribed_phonemes)

    errors = []
    words_with_errors = []
    current_phoneme_idx = 0

    for word in _words(text_reference):
        word_phonemes = _phonemize_word(word, lang)
        if not word_phonemes:
            continue

        word_indices = range(current_phoneme_idx, current_phoneme_idx + len(word_phonemes))
        current_phoneme_idx += len(word_phonemes)

        matched = set()
        for idx in word_indices:
            if idx < len(alignment_map):
                matched.update(alignment_map[idx])

        if not matched:
            errors.append({
                "position": word_indices.start,
                "expected": "".join(word_phonemes),
                "actual": "",
                "word": word,
                "actual_word": "",
            })
            words_with_errors.append(word)
            continue

        sorted_matched = sorted(matched)
        actual_words = []
        for tidx in sorted_matched:
            w = transcribed_map.get(tidx)
            if w is not None and (not actual_words or actual_words[-1] != w):
                actual_words.append(w)

        expected_seg = [expected_phonemes[i] for i in word_indices]
        actual_seg = [transcribed_phonemes[i] for i in sorted_matched]

        if Levenshtein.distance(expected_seg, actual_seg) > len(expected_seg) * WORD_ERROR_THRESHOLD:
            errors.append({
                "position": word_indices.start,
                "expected": "".join(expected_seg),
                "actual": "".join(actual_seg),
                "word": word,
                "actual_word": " ".join(actual_words),
            })
            words_with_errors.append(word)

    # De-duplicate while preserving order
    words_with_errors = list(dict.fromkeys(words_with_errors))

    expected_words = [w.lower() for w in _words(text_reference)]
    transcribed_words = [w.lower() for w in _words(transcription_clean)]
    word_error_rate = Levenshtein.distance(expected_words, transcribed_words) / max(1, len(expected_words))
    phoneme_error_rate = Levenshtein.distance(expected_phonemes, transcribed_phonemes) / max(1, len(expected_phonemes))

    return {
        "word_distance": word_distance,
        "word_error_rate": round(word_error_rate, 4),
        "phoneme_error_rate": round(phoneme_error_rate, 4),
        "errors": errors,
        "feedback": _feedback(words_with_errors),
        "transcribe": transcription,
        "expected_phonemes": expected_phonemes,
        "transcribed_phonemes": transcribed_phonemes,
        "words_with_errors": words_with_errors,
    }


def _feedback(words_with_errors):
    feedback = "🔊 Feedback on your pronunciation:\n"
    if words_with_errors:
        feedback += "❌ You need to better pronounce these words: " + ", ".join(words_with_errors) + "\n"
    else:
        feedback += "✅ Your pronunciation is excellent! 🎉\n"
    return feedback


# The formula used before the trained scorer weighted an acoustic distance (0.3), the phone
# error rate (0.4) and the word error rate (0.3). The acoustic term is not ported: as in
# OpenPronounce with ``acoustic=False``, its weight is spread over the two other terms.
SCORE_WEIGHTS = {"acoustic": 0.3, "phonemes": 0.4, "words": 0.3}


def compute_pronunciation_score(phoneme_error_rate, word_error_rate):
    """Combine the phone and word error rates into a 0-100 score (the formula used before the trained scorer).

    - ``phoneme_error_rate``: edited phonemes / expected phonemes, 4/7 of the weight.
    - ``word_error_rate``: edited words / expected words, 3/7 of the weight.

    Every component is clipped to [0, 100] before weighting.
    """
    clip = lambda x: min(100.0, max(0.0, x))
    phoneme_score = 100 * (1 - phoneme_error_rate)
    word_score = 100 * (1 - word_error_rate)
    total = SCORE_WEIGHTS["phonemes"] + SCORE_WEIGHTS["words"]
    final_score = (
        SCORE_WEIGHTS["phonemes"] / total * clip(phoneme_score)
        + SCORE_WEIGHTS["words"] / total * clip(word_score)
    )
    return round(clip(final_score), 2)


#: Unexpected speech makes the scores unreliable from this many phones on, and from this
#: share of the expected ones (one stray word in a long text does not).
EXTRA_SPEECH_MIN_PHONES = 5
EXTRA_SPEECH_RATIO = 0.25


def compare_audio_with_text(audio_1, text_reference, sampling_rate=SAMPLING_RATE, use_phone_model=True,
                            lang=DEFAULT_LANGUAGE, prosody=True, transcription=True, transcript=None):
    """Assess how well ``audio_1`` (16 kHz mono waveform) pronounces ``text_reference``.

    The score comes from a model trained on human ratings (see :mod:`phonemes.scorer`):
    ``scores`` carries the ``total``, ``accuracy``, ``fluency`` and ``prosodic`` dimensions.
    When the recording is too short to align the expected phones, ``scores`` is ``None`` and
    ``score`` falls back on the formula of :func:`compute_pronunciation_score`, also returned
    as ``formula_score`` in every case.

    ``transcription=False`` skips the word transcription, hence the second Wav2Vec2
    checkpoint: only the phone recognizer is loaded and run. The trained scores and the word
    reports are the same; ``transcribe`` and ``formula_score`` are ``None``.

    ``transcript`` is a transcription of ``audio_1`` made elsewhere (e.g. by Parakeet): it is used
    in place of the Wav2Vec2 word transcription, which is then neither loaded nor run.

    ``prosody=False`` skips the pitch and energy contours (pYIN is the slowest step
    after the neural models) and leaves ``prosody`` out of the result.

    Returns a JSON-serializable dict with ``score`` (0-100), ``scores``, ``formula_score``,
    ``differences`` (per-word errors, phonemes, feedback), ``transcribe``, ``language``,
    ``audio_quality`` (see :func:`phonemes.audio.quality`), ``reliable`` with its ``reasons``
    and ``prosody`` (``f0`` and ``energy`` contours). ``reliable`` is ``False`` when the
    recording does not match the sentence or is too quiet, clipped, noisy or short to be
    scored fairly: the scores are still returned, do not show them to a learner as they are.

    With the phone recognizer (``use_phone_model``, default), ``differences.errors`` and
    ``differences.phoneme_error_rate`` come from phones recognized directly in the audio;
    ``differences.words`` details every word and ``differences.alignment`` says whether the
    recording matches the sentence at all (``reliable``, ``sentence_probability``: another
    sentence, or only part of it, gets a low probability and a low score). Otherwise they
    are derived from the word transcription.
    """
    lang = get_language(lang).code

    if transcript is not None:
        differences = compare_transcriptions(transcript, text_reference, lang)
    elif transcription:
        differences = compare_transcriptions(transcribe(audio_1, lang), text_reference, lang)
    else:
        if not use_phone_model or scorer.load_scorer(lang) is None:
            raise ValueError(f"transcription=False needs the phone model and a trained scorer for {lang!r}")
        differences = {"transcribe": None, "word_error_rate": None, "phoneme_error_rate": None, "errors": [],
                       "words_with_errors": [], "feedback": ""}

    scores = None
    if use_phone_model:
        recognition = phones.recognize_phones(audio_1, sampling_rate, lang=lang)
        phone_result, analysis = phones.compare_phones(recognition, text_reference, lang, return_analysis=True)
        differences.update({
            "errors": phone_result["errors"],
            "words_with_errors": phone_result["words_with_errors"],
            "phoneme_error_rate": phone_result["phone_error_rate"],
            "expected_phones": phone_result["expected_phones"],
            "heard_phones": phone_result["heard_phones"],
            "heard_phones_confidence": phone_result["heard_phones_confidence"],
            "feedback": _feedback(phone_result["words_with_errors"]),
        })
        for key in ("words", "extra", "alignment"):
            if key in phone_result:
                differences[key] = phone_result[key]
        if analysis is not None and scorer.load_scorer(lang) is not None:
            features = scorer.features(analysis["analysis"], analysis["phone_probabilities"],
                                       analysis["word_probabilities"], analysis["threshold"], audio_1, sampling_rate)
            scores = scorer.score(features, lang)
            if "sentence_probability" in scores:
                # the trained match model replaces the threshold-based flag of compare_phones
                probability = scores.pop("sentence_probability")
                differences["alignment"]["sentence_probability"] = probability
                differences["alignment"]["reliable"] = probability >= 0.5

    formula_score = None
    if differences["word_error_rate"] is not None:
        formula_score = compute_pronunciation_score(differences["phoneme_error_rate"], differences["word_error_rate"])

    quality = audio.quality(audio_1, sampling_rate)
    reasons = [f"recording {issue.replace('_', ' ')}" for issue in quality["issues"]]
    word_reports = differences.get("words", [])
    missing = [w["word"] for w in word_reports if w.get("missing")]
    if not differences.get("alignment", {}).get("reliable", True):
        if missing and 2 * len(missing) <= len(word_reports):
            reasons.insert(0, "not said: " + ", ".join(missing))
        else:
            reasons.insert(0, "the recording does not match the sentence")
    unexpected = sum(len(e["heard"]) for e in differences.get("extra", []))
    if unexpected >= max(EXTRA_SPEECH_MIN_PHONES, EXTRA_SPEECH_RATIO * sum(len(w["expected"]) for w in word_reports)):
        reasons.append("speech that is not in the sentence")

    result = {
        "score": scores["total"] if scores else formula_score,
        "scores": scores,
        "formula_score": formula_score,
        "differences": differences,
        "feedback": differences["feedback"],
        "transcribe": differences["transcribe"],
        "language": lang,
        "audio_quality": quality,
        "reliable": not reasons,
        "reasons": reasons,
    }
    if prosody:
        energy = extract_energy(audio_1)
        f0 = interpolate_f0(extract_f0(audio_1, sampling_rate))
        result["prosody"] = {"f0": f0.tolist(), "energy": energy.tolist()}
    return result


# ---------------------------------------------------------------------------
# Prosody
# ---------------------------------------------------------------------------

def extract_f0(audio_waveform, sr=SAMPLING_RATE):
    """Fundamental frequency (pitch) contour, unvoiced frames set to 0."""
    f0, _, _ = librosa.pyin(audio_waveform, fmin=50, fmax=300, sr=sr)
    return np.nan_to_num(f0)


def extract_energy(audio_waveform):
    """RMS energy contour scaled to 0-250 so it can share an axis with F0."""
    energy = librosa.feature.rms(y=audio_waveform)
    scaler = MinMaxScaler(feature_range=(0, 250))
    return scaler.fit_transform(energy.T).flatten()


def interpolate_f0(f0):
    """Linearly interpolate unvoiced (0) frames so the pitch curve has no gaps."""
    f0 = np.array(f0, dtype=float)
    mask = f0 > 0
    if not mask.any():
        return f0
    return np.interp(np.arange(len(f0)), np.where(mask)[0], f0[mask])
