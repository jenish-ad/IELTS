"""Shape of Gemini's answer, given to it as the response schema (structured output) and validated on return."""

from pydantic import BaseModel, Field


class Correction(BaseModel):
    original: str = Field(description="the phrase as the candidate said it, quoted from the transcript")
    suggestion: str = Field(description="a corrected or stronger version")
    explanation: str = Field(description="why, in one short sentence")


class Criterion(BaseModel):
    score: int = Field(ge=0, le=10, description="0-10")
    feedback: str = Field(description="two or three sentences: what was good and what to improve")
    strengths: list[str] = Field(description="phrases from the transcript that show this criterion well")
    corrections: list[Correction] = Field(description="the most useful corrections, at most five")


class Assessment(BaseModel):
    vocabulary: Criterion = Field(description="Lexical Resource")
    grammar: Criterion = Field(description="Grammatical Range and Accuracy")
