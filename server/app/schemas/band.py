"""Request and response of ``POST /api/band/predict``: mirrors ``band.analyze()``.

The request carries, per answer, the results the other endpoints already returned. Only the fields the band
model reads are declared; anything else in them (the whole pronunciation or fluency result) is ignored, so the
client can send the results as it got them.
"""

from pydantic import BaseModel, ConfigDict, Field


class _Loose(BaseModel):
    model_config = ConfigDict(extra="ignore")


class PronunciationScores(_Loose):
    total: float
    accuracy: float
    fluency: float
    prosodic: float


class PronunciationWord(_Loose):
    unclear: bool = False


class PronunciationInput(_Loose):
    scores: PronunciationScores | None = None
    words: list[PronunciationWord] = []


class FluencyInput(_Loose):
    features: dict[str, float | int | None] | None = Field(default=None, description="`features` of a fluency result")


class Grade(_Loose):
    score: float = Field(ge=0, le=10)


class LanguageInput(_Loose):
    vocabulary: Grade
    grammar: Grade


class BandAnswer(_Loose):
    seconds: float = Field(ge=0, description="length of the answer")
    text: str = Field(default="", max_length=50_000, description="Parakeet's transcript of the answer")
    pronunciation: PronunciationInput | None = Field(default=None, description="its pronunciation result")
    fluency: FluencyInput | None = Field(default=None, description="its fluency result")
    language: LanguageInput | None = Field(default=None, description="its vocabulary and grammar result")


class BandRequest(BaseModel):
    answers: list[BandAnswer] = Field(min_length=1, max_length=30, description="every answer of the test")


class BandResult(BaseModel):
    band: float = Field(description="overall IELTS Speaking band, to the nearest half band")
    band_raw: float = Field(description="the prediction before rounding")
    baseline: float = Field(description="the band predicted with no information (the training average)")
    criteria: dict[str, float] = Field(description="bands each criterion added to or took from the baseline")
    features: dict[str, float | None] = Field(description="the model's inputs; null where not assessed")
    contributions: dict[str, float] = Field(description="bands each feature added to or took from the baseline")
    reliable: bool
    warnings: list[str]
