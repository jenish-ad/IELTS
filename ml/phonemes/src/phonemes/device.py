# Ported from OpenPronounce (https://github.com/OpenPronounce/OpenPronounce).
# Copyright (c) 2025-2026 Jean-François Lépine. AGPL-3.0-or-later: see LICENSE and NOTICE.
"""Torch device selection: CUDA when available, CPU otherwise.

:func:`set_device` (called by :func:`phonemes.load_models`) or ``$PHONEMES_DEVICE`` forces one.
"""

import logging
import os
from functools import lru_cache

import torch

logger = logging.getLogger(__name__)

DEVICE_ENV = "PHONEMES_DEVICE"
_forced = None


def set_device(name=None):
    """Force the device models run on (``cpu``, ``cuda``, ``cuda:1``, ``mps``); ``None`` or ``"auto"`` picks one.

    Call it before the models load: a model already loaded stays where it is.
    """
    global _forced
    _forced = None if name in (None, "", "auto") else name
    get_device.cache_clear()


@lru_cache(maxsize=1)
def get_device():
    """Return the torch device models run on.

    The device given to :func:`set_device` wins, then ``$PHONEMES_DEVICE``; otherwise CUDA if
    available, else CPU. Resolved once per process (until :func:`set_device` is called again).
    """
    name = _forced or os.environ.get(DEVICE_ENV)
    if not name or name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(name)
    logger.info("Using device %s", device)
    return device
