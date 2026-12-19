"""Request and response of ``POST /api/language/analyze``: mirrors ``language.analyze()``.

Keep ``web-client/src/types/language.ts`` in step.
"""

from pydantic import BaseModel, Field


class LanguageRequest(BaseModel):
    transcript: str = Field(min_length=1, max_length=10_000, description="what the candidate said, as transcribed")
    question: str | None = Field(default=None, max_length=2_000, description="the question the candidate answered")


class Correction(BaseModel):
    original: str = Field(description="the phrase as the candidate said it, quoted from the transcript")
    suggestion: str = Field(description="a corrected or stronger version")
    explanation: str


class Criterion(BaseModel):
    score: int = Field(ge=0, le=10, description="0-10")
    feedback: str = Field(description="two or three sentences to the candidate")
    strengths: list[str] = Field(description="phrases from the transcript that show this criterion well")
    corrections: list[Correction] = Field(description="at most five, the most useful first")


class LanguageResult(BaseModel):
    vocabulary: Criterion = Field(description="IELTS Lexical Resource")
    grammar: Criterion = Field(description="IELTS Grammatical Range and Accuracy")
    model: str = Field(description="the Gemini model that graded")
