"""Kannada front end: Kannada script -> Alpa's 47 phoneme tokens + syllable weight.

The token inventory, token order, punctuation and weight values are identical to
Alpa's Sanskrit front end, so weights trained on Sanskrit are a drop-in start for
Kannada and no new phoneme rows are needed. Short and long e/o share the tokens
``e`` and ``o``; syllable weight (laghu/guru) carries their length difference.
Aspirated stops are written as the plain stop followed by ``H`` (the
voiceless breath/visarga token) at Kannada inference; listening tests showed
that this keeps medial aspiration clearer than the original ``h`` token.
Retroflex ``ಳ`` is written ``l`` because the shared inventory has no separate
retroflex-lateral token.

Adapted from Alpa by Ekansh Srivastva (Apache-2.0) and tiny-voca by Muhammed
Nazeem (Apache-2.0).
"""

from dataclasses import dataclass
import hashlib
import json
import re
import unicodedata

FRONTEND_VERSION = 1

PAD, BOS, EOS, SP, UNK = "<pad>", "<bos>", "<eos>", "<sp>", "<unk>"
SPECIALS = (PAD, BOS, EOS, SP, UNK)
DANDA, DOUBLE_DANDA, YATI = "|", "||", "<yati>"
PUNCTUATION = (",", "?", "!", DANDA, DOUBLE_DANDA, YATI)
VOWELS = ("a", "A", "i", "I", "u", "U", "f", "e", "E", "o", "O")
CONSONANTS = ("k", "g", "N", "c", "j", "Y", "w", "q", "R", "t", "d", "n", "p", "b", "m", "y", "r", "l", "v", "S", "z", "s", "h")
MARKS = ("M", "H")
# Appended after Alpa's 47 symbols: short e/o and retroflex lateral.
EXTRA_PHONES = ("e_short", "o_short", "L")
PHONES = VOWELS + CONSONANTS + MARKS + EXTRA_PHONES
# Append-only: the order must match Alpa's symbols so its voices transfer.
SYMBOLS = SPECIALS + PUNCTUATION + PHONES
SYMBOL_TO_ID = {symbol: index for index, symbol in enumerate(SYMBOLS)}
PHONE_SET = frozenset(PHONES)
PHONE_IDS = frozenset(SYMBOL_TO_ID[p] for p in PHONES) | {SYMBOL_TO_ID[UNK]}
VOWEL_SET = frozenset(VOWELS + ("e_short", "o_short"))
VOICELESS = frozenset("kcwtpSzsH")
WEIGHT_NONE, LAGHU, GURU = 0, 1, 2

# Independent vowels: char -> (token, long)
_INDEPENDENT = {
    "ಅ": ("a", False), "ಆ": ("A", True), "ಇ": ("i", False), "ಈ": ("I", True),
    "ಉ": ("u", False), "ಊ": ("U", True), "ಋ": ("f", True), "ೠ": ("f", True),
    "ಌ": ("l", True), "ೡ": ("l", True), "ಎ": ("e_short", False), "ಏ": ("e", True),
    "ಐ": ("E", True), "ಒ": ("o_short", False), "ಓ": ("o", True), "ಔ": ("O", True),
}
# Vowel signs: char -> (token, long)
_SIGNS = {
    "ಾ": ("A", True), "ಿ": ("i", False), "ೀ": ("I", True), "ು": ("u", False), "ೂ": ("U", True),
    "ೃ": ("f", True), "ೄ": ("f", True), "ೆ": ("e_short", False), "ೇ": ("e", True), "ೈ": ("E", True),
    "ೊ": ("o_short", False), "ೋ": ("o", True), "ೌ": ("O", True),
}
# Consonants: char -> (plain token, aspirated)
_CONSONANTS = {
    "ಕ": ("k", False), "ಖ": ("k", True), "ಗ": ("g", False), "ಘ": ("g", True), "ಙ": ("N", False),
    "ಚ": ("c", False), "ಛ": ("c", True), "ಜ": ("j", False), "ಝ": ("j", True), "ಞ": ("Y", False),
    "ಟ": ("w", False), "ಠ": ("w", True), "ಡ": ("q", False), "ಢ": ("q", True), "ಣ": ("R", False),
    "ತ": ("t", False), "ಥ": ("t", True), "ದ": ("d", False), "ಧ": ("d", True), "ನ": ("n", False),
    "ಪ": ("p", False), "ಫ": ("p", True), "ಬ": ("b", False), "ಭ": ("b", True), "ಮ": ("m", False),
    "ಯ": ("y", False), "ರ": ("r", False), "ಱ": ("r", False), "ಲ": ("l", False), "ವ": ("v", False),
    "ಶ": ("S", False), "ಷ": ("z", False), "ಸ": ("s", False), "ಹ": ("h", False), "ಳ": ("L", False),
    "ೞ": ("L", False),
}
_VIRAMA, _ANUSVARA, _VISARGA = "್", "ಂ", "ಃ"
_UNSPOKEN = frozenset((0x200B, 0x200C, 0x200D, 0xFEFF, 0x0951, 0x0952, 0x0CBC))  # zero-width joiners, vowel signs of other scripts
_CLASS_NASAL = {
    **dict.fromkeys("kgN", "N"), **dict.fromkeys("cjY", "Y"), **dict.fromkeys("wqR", "R"),
    **dict.fromkeys("tdn", "n"), **dict.fromkeys("pbm", "m"),
}

_QUOTES = dict.fromkeys(map(ord, "'\"`´‘’‚‛“”„‟«»‹›ʼ"))
_MARKS_TO_TOKEN = {"।": DANDA, ".": DANDA, "॥": DOUBLE_DANDA, "|": DANDA, "?": "?", "!": "!",
                   ",": ",", ";": ",", ":": ",", "…": ",", "–": ",", "—": ",", "‹": ",", "›": ",", "/": ","}
_DIGITS = "0-9೦-೯"
_VERSE_NUMBER = re.compile(rf"([।॥])\s*[{_DIGITS}]+(?:\s*[/.\-]\s*[{_DIGITS}]+)*\s*(?=[।॥]|$)")
_PIECE = re.compile(r"\s+|([" + re.escape("".join(_MARKS_TO_TOKEN)) + r"])")


@dataclass(frozen=True)
class Phonemized:
    symbols: tuple
    ids: tuple
    weight: tuple
    unknown: tuple

    def __len__(self):
        return len(self.ids)


def frontend_identity():
    return {"frontend": "kannada-alpa", "frontend_version": FRONTEND_VERSION, "symbols": list(SYMBOLS)}


def frontend_fingerprint():
    return hashlib.sha256(json.dumps(frontend_identity(), sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def normalize_text(text):
    """Canonical text before tokenisation: spoken Kannada letters and pauses."""
    text = unicodedata.normalize("NFC", text).replace("\u00a0", " ")
    text = text.translate(_QUOTES)
    text = re.sub(rf"(?<=[\u0C80-\u0CFF]):-?", ",", text)
    text = re.sub(r"\([^)]*\)", " ", text)                 # editorial insertions are not recited
    text = _VERSE_NUMBER.sub(r"\1", text)
    text = re.sub(r"\s-+\s", " , ", text).replace("-", "")  # a spaced hyphen pauses, a plain one joins
    return re.sub(r"\s+", " ", text).strip()
def word_phones(word):
    """One written word -> logical phones and unknown runs.

    A logical phone is ``("V", token, long)``, ``("C", token, aspirated)``,
    ``("M", token, False)`` or ``("H", token, False)``. Consonants carry their
    inherent ``a`` unless a vowel sign or virama follows.
    """
    units, unknown = [], []
    open_consonant = False
    stray = ""
    for char in word + " ":
        if ord(char) in _UNSPOKEN:
            continue
        if char.isspace():
            if open_consonant:
                units.append(("V", "a", False))
                open_consonant = False
            continue
        if char in _MARKS_TO_TOKEN:
            if open_consonant:
                units.append(("V", "a", False))
                open_consonant = False
            if stray:
                unknown.append(stray)
                stray = ""
            continue
        if char == _VIRAMA:
            open_consonant = False
            continue
        if char == _ANUSVARA:
            if open_consonant:
                units.append(("V", "a", False))
                open_consonant = False
            units.append(("M", "M", False))
            continue
        if char == _VISARGA:
            if open_consonant:
                units.append(("V", "a", False))
                open_consonant = False
            units.append(("H", "H", False))
            continue
        if char in _SIGNS:
            token, long = _SIGNS[char]
            units.append(("V", token, long))
            open_consonant = False
            continue
        if char not in _INDEPENDENT and char not in _CONSONANTS and char not in ("ಽ", "ॐ"):
            if open_consonant:
                units.append(("V", "a", False))
                open_consonant = False
            if not stray:
                units.append(("C", UNK, False))
            stray += char
            continue
        if stray:
            unknown.append(stray)
            stray = ""
        if char in _INDEPENDENT:
            if open_consonant:
                units.append(("V", "a", False))
                open_consonant = False
            token, long = _INDEPENDENT[char]
            units.append(("V", token, long))
        elif char in _CONSONANTS:
            if open_consonant:
                units.append(("V", "a", False))
            token, aspirated = _CONSONANTS[char]
            units.append(("C", token, aspirated))
            open_consonant = True
        else:
            if open_consonant:
                units.append(("V", "a", False))
                open_consonant = False
            if char == "ॐ":
                units.extend((("V", "o", True), ("C", "m", False)))
    if stray:
        unknown.append(stray)
    return units, unknown


def _pronounce(pieces):
    """Anusvara becomes the nasal of the following stop's class, or m at a
    pause; lists are changed in place."""
    for index, units in enumerate(pieces):
        if isinstance(units, str):
            continue
        for i, unit in enumerate(units):
            if unit[0] != "M":
                continue
            if i + 1 < len(units) and units[i + 1][0] == "C":
                nasal = _CLASS_NASAL.get(units[i + 1][1])
                if nasal:
                    units[i] = ("C", nasal, False)
            elif i + 1 == len(units) and (index + 1 == len(pieces) or isinstance(pieces[index + 1], str)):
                units[i] = ("C", "m", False)


def _weigh(units):
    """Syllable weights for one stretch of speech between pauses: guru on a long
    vowel, before anusvara/visarga, or before two or more consonants."""
    weights = [WEIGHT_NONE] * len(units)
    vowels = [i for i, unit in enumerate(units) if unit[0] == "V"]
    for n, i in enumerate(vowels):
        between = units[i + 1:vowels[n + 1] if n + 1 < len(vowels) else len(units)]
        consonants = sum(1 for unit in between if unit[0] in ("C", "M", "H"))
        heavy = units[i][2] or consonants >= 2 or any(unit[0] in ("M", "H") for unit in between)
        weights[i] = GURU if heavy else LAGHU
    return weights


def tokenize(pieces):
    pieces = [list(piece) if not isinstance(piece, str) else piece for piece in pieces]
    _pronounce(pieces)
    symbols, weight = [BOS], [WEIGHT_NONE]
    start = 0
    while start < len(pieces):
        if isinstance(pieces[start], str):
            if symbols[-1] != pieces[start]:
                symbols.append(pieces[start])
                weight.append(WEIGHT_NONE)
            start += 1
            continue
        end = start
        while end < len(pieces) and not isinstance(pieces[end], str):
            end += 1
        flat = [unit for word in pieces[start:end] for unit in word]
        weights = iter(_weigh(flat))
        for word in pieces[start:end]:
            if symbols[-1] in PHONE_SET or symbols[-1] == UNK:
                symbols.append(SP)
                weight.append(WEIGHT_NONE)
            for kind, token, flag in word:
                level = next(weights)
                if kind == "V":
                    symbols.append(token)
                    weight.append(level)
                elif kind == "C":
                    symbols.append(token)
                    weight.append(WEIGHT_NONE)
                    if token != UNK and flag:
                        symbols.append("H")
                        weight.append(WEIGHT_NONE)
                else:
                    symbols.append(token)
                    weight.append(WEIGHT_NONE)
        start = end
    symbols.append(EOS)
    weight.append(WEIGHT_NONE)
    if not any(s in PHONE_SET or s == UNK for s in symbols):
        raise ValueError("the text has nothing to pronounce")
    return symbols, weight


def phonemize(text):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("text must not be empty")
    pieces, unknown = [], []
    for piece in _PIECE.split(normalize_text(text)):
        if not piece:
            continue
        if piece in _MARKS_TO_TOKEN:
            pieces.append(_MARKS_TO_TOKEN[piece])
            continue
        units, odd = word_phones(piece)
        unknown.extend(odd)
        if units:
            pieces.append(units)
    symbols, weight = tokenize(pieces)
    return Phonemized(tuple(symbols), tuple(SYMBOL_TO_ID[s] for s in symbols), tuple(weight), tuple(unknown))
