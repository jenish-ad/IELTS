"""What the transcript says about fluency: syllables, clause boundaries, repetitions, written fillers."""

import functools
import re

#: Fillers, when the transcriber writes them (Parakeet mostly does not).
FILLERS = {"um", "uh", "erm", "er", "ah", "hmm", "mm", "uhm", "umm", "uhh", "eh"}

#: Words that start a new clause: a pause just before one is a natural break, not a hesitation.
CLAUSE_STARTERS = {
    "and", "but", "so", "because", "cause", "or", "then", "which", "who", "when", "where", "while", "if",
    "although", "though", "since", "that", "like", "well", "actually", "also", "however", "yeah", "yes", "no",
}

#: Punctuation that Parakeet puts at a clause or sentence end.
_BOUNDARY_PUNCTUATION = tuple(",.?!;:")

#: Words that are often said twice on purpose ("had had", "that that", "very very").
_LEGIT_DOUBLES = {"had", "that", "very", "really", "no", "bye", "so"}

_ONES = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven",
         "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"]
_TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]


def clean(word: str) -> str:
    """Lowercase, with the surrounding punctuation stripped: ``"Hello,"`` -> ``"hello"``."""
    return re.sub(r"^[^\w']+|[^\w']+$", "", word.lower())


def ends_clause(word: str) -> bool:
    return word.rstrip().endswith(_BOUNDARY_PUNCTUATION)


def number_words(number: int) -> list[str]:
    """``27`` -> ``["twenty", "seven"]``; years like 2019 are read as "twenty nineteen"."""
    if number < 20:
        return [_ONES[number]]
    if number < 100:
        return [_TENS[number // 10]] + ([_ONES[number % 10]] if number % 10 else [])
    if 1100 <= number <= 2099 and number % 100 and number // 100 != 20:  # a year: "nineteen ninety"
        return number_words(number // 100) + number_words(number % 100)
    if number < 1000:
        rest = number_words(number % 100) if number % 100 else []
        return number_words(number // 100) + ["hundred"] + rest
    if number < 1_000_000:
        rest = number_words(number % 1000) if number % 1000 else []
        return number_words(number // 1000) + ["thousand"] + rest
    return ["many"] * 3


def is_filler(word: str) -> bool:
    return clean(word) in FILLERS


@functools.cache
def load_dictionary() -> dict:
    try:
        import cmudict
    except ImportError:  # pragma: no cover - a dependency, but keep going without it
        return {}
    return cmudict.dict()


def _guess_syllables(word: str) -> int:
    """Vowel groups, for words the dictionary lacks: rough, but never 0."""
    groups = re.findall(r"[aeiouy]+", word)
    count = len(groups)
    if word.endswith("e") and not word.endswith(("le", "ee", "ye")) and count > 1:
        count -= 1
    return max(1, count)


@functools.cache
def syllables(word: str) -> int:
    """Syllables in a spoken word, from CMUdict (vowels marked with a stress digit), else guessed.

    Numbers are counted as spoken (``"27"`` has 4); a word of only punctuation has 0.
    """
    word = clean(word)
    if not word:
        return 0
    if word.isdigit():
        return sum(syllables(w) for w in number_words(int(word)))
    parts = [p for p in re.split(r"[-_]", word) if p]
    if len(parts) > 1:
        return sum(syllables(p) for p in parts)
    pronunciations = load_dictionary().get(word)
    if pronunciations:
        counts = [sum(phone[-1].isdigit() for phone in p) for p in pronunciations]
        return max(1, min(counts))
    digits = re.sub(r"\D", "", word)
    if digits and len(digits) == len(word.replace("'", "")) - 2:  # "1st", "20th"
        return sum(syllables(w) for w in number_words(int(digits)))
    return _guess_syllables(word.replace("'", ""))


def repetitions(words: list[str], max_n: int = 3) -> list[tuple[int, int]]:
    """Immediate repeats of one to ``max_n`` words ("I I", "I think I think"), as ``(start, end)`` word indices
    of the repeated copy (end exclusive). Fillers are skipped; doubles often said on purpose are not counted."""
    tokens = [clean(w) for w in words]
    index = [i for i, t in enumerate(tokens) if t and t not in FILLERS]
    tokens = [tokens[i] for i in index]
    found, i = [], 0
    while i < len(tokens):
        for n in range(max_n, 0, -1):
            if i + 2 * n <= len(tokens) and tokens[i:i + n] == tokens[i + n:i + 2 * n]:
                if n == 1 and tokens[i] in _LEGIT_DOUBLES:
                    continue
                found.append((index[i + n], index[i + 2 * n - 1] + 1))
                i += n
                break
        else:
            i += 1
    return found
