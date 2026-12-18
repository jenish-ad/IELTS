"""ielts-phonemes: phoneme-level pronunciation assessment, ported from OpenPronounce.

Typical usage::

    import phonemes
    from phonemes.audio import load

    phonemes.load_models(device="cpu")             # once, at startup
    waveform = load("recording.wav")               # 16 kHz mono float32
    result = phonemes.analyze(waveform, "Hello, I am a developer")   # read sentence
    result = phonemes.analyze(waveform)            # free speech, no expected text
    print(result["scores"], result["words_with_errors"] or result["unclear_words"])

See :func:`phonemes.analyze` for the result fields.
"""

from .api import analyze, load_models, models_loaded

__version__ = "0.1.0"

__all__ = ["__version__", "analyze", "load_models", "models_loaded"]
