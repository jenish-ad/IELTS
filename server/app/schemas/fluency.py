"""Response of ``POST /api/fluency/analyze``: mirrors ``fluency.analyze()``, with the transcript it used."""

from pydantic import BaseModel, Field

from app.schemas.parakeet import Transcript


class Pause(BaseModel):
    start: float = Field(description="seconds")
    end: float = Field(description="seconds")
    duration: float = Field(description="seconds")
    kind: str = Field(description='"boundary" (at a clause break) or "mid_clause" (a hesitation)')
    long: bool = Field(description="1 s or more")
    after: str = Field(description="the word before the pause")


class Filler(BaseModel):
    word: str = Field(description='"um", "uh" and the like, as transcribed')
    start: float = Field(description="seconds")


class Repetition(BaseModel):
    text: str = Field(description="the repeated word or phrase")
    start: float = Field(description="seconds")
    end: float = Field(description="seconds")


class FluencyFeatures(BaseModel):
    articulation_rate: float = Field(description="syllables per second, pauses left out")
    speech_rate: float = Field(description="syllables per second, pauses included")
    pause_ratio: float = Field(description="share of the answer spent in pauses, 0-1")
    mean_length_of_run: float = Field(description="syllables between pauses and fillers")
    mid_clause_pauses_per_minute: float
    boundary_pauses_per_minute: float
    long_pauses_per_minute: float = Field(description="pauses of 1 s or more")
    fillers_per_minute: float
    repetitions_per_100_words: float
    part2_coverage: float | None = Field(description="Part 2 only: share of the two minutes spoken, 0-1")
    word_count: int
    syllable_count: int
    answer_seconds: float = Field(description="from the first word to the last")
    speaking_seconds: float = Field(description="answer_seconds without the pauses")


class FluencyAnalysis(BaseModel):
    score: float | None = Field(ge=0, le=1, description="0-1, the weighted sub-scores; null without speech")
    reliable: bool = Field(description="false for answers under 15 s or 30 words")
    subscores: dict[str, float] = Field(description="every scored feature mapped to 0-1, 1 = fluent")
    features: FluencyFeatures | None
    pauses: list[Pause]
    fillers: list[Filler]
    repetitions: list[Repetition]
    warnings: list[str]
    transcript: Transcript = Field(description="Parakeet's transcript, which the analysis used")
