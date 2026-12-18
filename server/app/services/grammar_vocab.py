"""Thin adapter between the API and the ``grammar_vocab`` ML module."""

import grammar_vocab

from app.schemas.grammar_vocab import GrammarVocabularyAnalysis


def load(_device: str) -> None:
    grammar_vocab.load_models()


def is_ready() -> bool:
    return grammar_vocab.models_loaded()


def analyze(
    transcript: str,
    pronunciation_error_rate: float | None,
    api_key: str | None,
    model: str,
) -> GrammarVocabularyAnalysis:
    result = grammar_vocab.analyze(
        transcript,
        pronunciation_error_rate=pronunciation_error_rate,
        api_key=api_key,
        model=model,
    )
    return GrammarVocabularyAnalysis.model_validate(result)
