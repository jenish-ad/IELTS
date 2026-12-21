"""ielts-band: the overall IELTS Speaking band of a test, from the results of the other modules.

Typical usage::

    import band

    band.load_models()
    result = band.analyze([
        {"seconds": 42.0, "text": "...", "pronunciation": phonemes_result, "fluency": fluency_result,
         "language": language_result},
        ...
    ])
    result["band"], result["criteria"]

See :func:`band.analyze` for the result fields and :mod:`band.features` for the answer fields.
"""

from .api import analyze, load_models, models_loaded, round_band
from .features import FEATURES, test_features

__version__ = "0.1.0"

__all__ = ["FEATURES", "__version__", "analyze", "load_models", "models_loaded", "round_band", "test_features"]
