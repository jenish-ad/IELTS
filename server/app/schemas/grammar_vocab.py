"""Request and response models for grammar, vocabulary and overall band assessment."""

from typing import Annotated

from pydantic import BaseModel, Field, StringConstraints

Transcript = Annotated[str, StringConstraints(strip_whitespace=True, min_length=20, max_length=10_000)]


class GrammarVocabularyRequest(BaseModel):
    transcript: Transcript
    pronunciation_error_rate: float | None = Field(
        default=None,
        ge=0,
        allow_inf_nan=False,
        description="Raw phoneme error ratio",
    )


class GrammarVocabularyAnalysis(BaseModel):
    grammar_score: float = Field(ge=0, le=9, description="IELTS Grammatical Range and Accuracy band")
    vocabulary_score: float = Field(ge=0, le=9, description="IELTS Lexical Resource band")
    grammar_feedback: str
    vocabulary_feedback: str
    grammar_strengths: list[str]
    grammar_improvements: list[str]
    vocabulary_strengths: list[str]
    vocabulary_improvements: list[str]
    predicted_band: float | None = Field(default=None, ge=0, le=9)
    prediction_unavailable_reason: str | None = None
