"""Response of ``POST /api/phonemes/analyze``: mirrors ``phonemes.analyze()``.

Field names follow OpenPronounce's ``docs/reference.md``. Keep ``web-client/src/types/pronunciation.ts`` in step.
"""

from typing import Literal

from pydantic import BaseModel, Field

from app.schemas.parakeet import Transcript


class Scores(BaseModel):
    """0-100, ten times the raters' 0-10 scale: a good learner reading sits around 80."""

    total: float
    accuracy: float
    fluency: float
    prosodic: float


class PhoneDetail(BaseModel):
    expected: str = Field(description="expected sound (IPA)")
    heard: str = Field(description="sound heard instead, empty when nothing was heard; equals expected when right")
    confidence: float = Field(description="probability that the sound is wrong, 0-1")
    start: float | None = Field(default=None, description="seconds")
    end: float | None = Field(default=None, description="seconds")


class WordResult(BaseModel):
    word: str
    position: int = Field(description="index of the word in the sentence (read) or the transcript (free)")
    start: float | None = Field(description="seconds, None when unknown")
    end: float | None
    expected: str = Field(description="expected sounds (IPA)")
    heard: str = Field(description="sounds heard (IPA)")
    confidence: float = Field(description="probability that the word is wrong, 0-1")
    mispronounced: bool = Field(description="read mode: the raters would likely reject the word")
    unclear: bool = Field(description="free mode: the word was hard to make out")
    missing: bool = Field(description="read mode: the word was not said at all")
    guessed: bool = Field(description="the word is not in the dictionary: its expected sounds are a guess, never blamed")
    phones: list[PhoneDetail]


class ExtraSpeech(BaseModel):
    """Speech that is not in the sentence (read mode)."""

    after: int | None
    before: int | None
    start: float
    end: float
    heard: list[str]


class Alignment(BaseModel):
    """Does the recording match the sentence at all (read mode)."""

    reliable: bool
    sentence_probability: float | None = None
    log_likelihood_per_phone: float
    plausible_phone_ratio: float


class Segment(BaseModel):
    """A part of a free-speech recording, cut at its pauses."""

    start: float
    end: float
    transcribe: str
    scores: Scores | None


class AudioQuality(BaseModel):
    duration: float
    level_db: float | None
    clipping_ratio: float
    snr_db: float | None
    issues: list[str] = Field(description="too_short, silent, too_quiet, clipped, noisy")


class PhonemeAnalysis(BaseModel):
    mode: Literal["read", "free"]
    expected_text: str | None
    score: float | None = Field(description="0-100, the total of scores")
    scores: Scores | None
    transcribe: str = Field(description="what the word recognizer (Parakeet) heard")
    language: str
    duration: float = Field(description="seconds")
    words: list[WordResult]
    words_with_errors: list[str] = Field(description="read mode: mispronounced or missing words")
    unclear_words: list[str] = Field(description="free mode: unclear words")
    extra: list[ExtraSpeech]
    alignment: Alignment | None
    phoneme_error_rate: float | None
    word_error_rate: float | None
    segments: list[Segment]
    speech_duration: float | None
    audio_quality: AudioQuality
    reliable: bool = Field(description="false: the scores are returned but should not be shown as they are")
    reasons: list[str]
    transcript: Transcript = Field(description="Parakeet's transcript, with word timestamps, that the analysis used")
