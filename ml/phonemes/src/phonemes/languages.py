# Ported from OpenPronounce (https://github.com/OpenPronounce/OpenPronounce).
# Copyright (c) 2025-2026 Jean-François Lépine. AGPL-3.0-or-later: see LICENSE and NOTICE.
"""The supported language: English only.

A language binds a 2-letter code to the Wav2Vec2 CTC checkpoint used for word
transcription. The phone recognizer (see :mod:`phonemes.phones`) is shared.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Language:
    code: str
    asr_model: str
    name: str
    #: Recognizer tokens also accepted for a phone of the lexicon: what native speakers are
    #: heard to say where the lexicon expects that phone. English needs none.
    variants: tuple = ()

    def accepted(self, phone):
        """Tokens accepted for ``phone`` besides itself."""
        return dict(self.variants).get(phone, ())


DEFAULT_LANGUAGE = "en"

LANGUAGES = {
    "en": Language("en", "facebook/wav2vec2-large-960h", "English"),
}


def get_language(code):
    """Return the :class:`Language` for ``code`` or raise ``ValueError`` listing the supported codes."""
    try:
        return LANGUAGES[code]
    except KeyError:
        raise ValueError(f"unsupported language {code!r}, expected one of: {', '.join(LANGUAGES)}") from None
