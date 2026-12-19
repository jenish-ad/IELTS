"""Parakeet's word pieces -> words with timestamps and a confidence.

Parakeet emits SentencePiece tokens: a token that starts a word begins with a space
(``" He"``, ``"ll"``, ``"o"``, ``","`` make ``"Hello,"``). Punctuation stays on the word it
follows, as in the transcript. Its timestamps sit on an 80 ms grid (one encoder frame).
"""

import math

#: Seconds per encoder frame: the length given to a token without an end timestamp.
FRAME_SECONDS = 0.08


def group_words(tokens, starts, ends=None, logprobs=None, offset=0.0):
    """Words of one transcribed piece, each ``{"word", "start", "end", "confidence"}``.

    ``starts`` / ``ends`` are the tokens' times in seconds from the start of the piece, ``offset``
    is where the piece starts in the recording. ``confidence`` is the geometric mean of the
    tokens' probabilities, 0-1 (``None`` without ``logprobs``).
    """
    words = []
    for i, token in enumerate(tokens):
        start = starts[i]
        end = ends[i] if ends is not None else (starts[i + 1] if i + 1 < len(starts) else start + FRAME_SECONDS)
        if not words or token.startswith(" "):
            if not token.strip():
                continue
            words.append({"text": token.strip(), "start": start, "end": end, "logprobs": []})
        else:
            words[-1]["text"] += token
            words[-1]["end"] = max(words[-1]["end"], end)
        if logprobs is not None:
            words[-1]["logprobs"].append(logprobs[i])

    out = []
    for word in words:
        if not any(c.isalnum() for c in word["text"]):
            # a lone punctuation mark that opens the piece: nothing to show it on
            continue
        out.append({
            "word": word["text"],
            "start": round(offset + word["start"], 3),
            "end": round(offset + max(word["end"], word["start"]), 3),
            "confidence": round(math.exp(sum(word["logprobs"]) / len(word["logprobs"])), 4)
            if word["logprobs"] else None,
        })
    return out
