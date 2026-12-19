"""Public entry points of the module: :func:`load_models` and :func:`analyze`.

The model is NVIDIA's Parakeet TDT 0.6B v2 (English, punctuated and capitalized output), run
from its ONNX export by `onnx-asr <https://github.com/istupakov/onnx-asr>`_ on ONNX Runtime:
no NeMo and no torch, so it imports and loads in a few seconds.
"""

import logging
import os
import threading

import numpy as np

from .chunks import SAMPLE_RATE, split_points
from .words import group_words

logger = logging.getLogger(__name__)

#: onnx-asr name of the model; ``$PARAKEET_MODEL`` picks another one (e.g. ``nemo-parakeet-tdt-0.6b-v3``,
#: multilingual, or ``nemo-parakeet-ctc-0.6b``, closer to what was said but without punctuation).
DEFAULT_MODEL = "nemo-parakeet-tdt-0.6b-v2"
MODEL_ENV = "PARAKEET_MODEL"

_model = None
_model_name = None
_lock = threading.Lock()


def _providers(device):
    """ONNX Runtime execution providers for a server device name (``auto``, ``cpu``, ``cuda``, ``cuda:1``, ...)."""
    import onnxruntime as rt

    available = rt.get_available_providers()
    name = (device or "auto").lower()
    if name != "cpu" and name != "mps" and "CUDAExecutionProvider" in available:
        index = int(name.split(":", 1)[1]) if name.startswith("cuda:") else 0
        return [("CUDAExecutionProvider", {"device_id": index}), "CPUExecutionProvider"]
    if name.startswith("cuda"):
        logger.warning("device %s asked for, but this ONNX Runtime has no CUDA provider: Parakeet runs on CPU", device)
    return ["CPUExecutionProvider"]


def load_models(device=None):
    """Load the model once; downloaded from the Hugging Face Hub on first use (about 2.5 GB, kept in ``$HF_HOME``).

    ``device`` is ``"cpu"``, ``"cuda"``, ``"cuda:1"`` or ``None`` / ``"auto"`` (CUDA when this ONNX
    Runtime has it). Without this call the model loads on the first :func:`analyze`.
    """
    global _model, _model_name
    with _lock:
        if _model is not None:
            return
        import onnx_asr

        name = os.environ.get(MODEL_ENV) or DEFAULT_MODEL
        logger.info("Loading %s", name)
        _model = onnx_asr.load_model(name, providers=_providers(device)).with_timestamps()
        _model_name = name
    logger.info("parakeet model loaded")


def models_loaded():
    """True once :func:`load_models` has run."""
    return _model is not None


def analyze(waveform):
    """Transcribe a 16 kHz mono float32 waveform. Returns a JSON-serializable dict:

    - ``text``: the transcript, punctuated and capitalized;
    - ``words``: every word with ``word`` (punctuation included, as in ``text``), ``start`` and
      ``end`` (seconds, on an 80 ms grid) and ``confidence`` (0-1, the model's own probability);
    - ``duration``: seconds of audio; ``model``: the onnx-asr model name.
    """
    waveform = np.asarray(waveform, dtype=np.float32)
    if waveform.ndim != 1:
        raise ValueError(f"expected a mono waveform (1-D array), got shape {waveform.shape}")
    load_models()

    texts, words = [], []
    points = split_points(waveform)
    for start, end in zip(points, points[1:]):
        if end - start < SAMPLE_RATE // 10:  # under 100 ms: nothing to recognize
            continue
        result = _model.recognize(waveform[start:end], sample_rate=SAMPLE_RATE)
        if result.text.strip():
            texts.append(result.text.strip())
        if result.tokens and result.timestamps:
            words.extend(group_words(result.tokens, result.timestamps, result.end_timestamps, result.logprobs,
                                     offset=start / SAMPLE_RATE))
    return {
        "text": " ".join(texts),
        "words": words,
        "duration": round(len(waveform) / SAMPLE_RATE, 3),
        "model": _model_name,
    }
