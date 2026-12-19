"""Response of ``POST /api/parakeet/transcribe``: mirrors ``parakeet.analyze()``.

Keep ``web-client/src/types/transcript.ts`` in step.
"""

from pydantic import BaseModel, Field


class TranscriptWord(BaseModel):
    word: str = Field(description="the word with the punctuation that follows it, as in text")
    start: float = Field(description="seconds")
    end: float = Field(description="seconds")
    confidence: float | None = Field(description="the model's probability for the word, 0-1")


class Transcript(BaseModel):
    text: str = Field(description="what Parakeet heard, punctuated and capitalized")
    words: list[TranscriptWord]
    duration: float = Field(description="seconds")
    model: str
