"""Correction rules for typical OCR mistakes:
a) look-alike letters from another alphabet inside a word (Latin A / Cyrillic А / Greek Α);
b) Spanish numbers: a digit read where the format needs a letter (DNI letter, support number)."""

import re
import unicodedata


# Groups of letters that look the same; each maps alphabet -> letter.
LOOKALIKE_GROUPS = [
    {"LATIN": "A", "CYRILLIC": "А", "GREEK": "Α"}, {"LATIN": "B", "CYRILLIC": "В", "GREEK": "Β"},
    {"LATIN": "C", "CYRILLIC": "С"},               {"LATIN": "E", "CYRILLIC": "Е", "GREEK": "Ε"},
    {"LATIN": "H", "CYRILLIC": "Н", "GREEK": "Η"}, {"LATIN": "I", "CYRILLIC": "І", "GREEK": "Ι"},
    {"LATIN": "J", "CYRILLIC": "Ј"},               {"LATIN": "K", "CYRILLIC": "К", "GREEK": "Κ"},
    {"LATIN": "M", "CYRILLIC": "М", "GREEK": "Μ"}, {"LATIN": "N", "GREEK": "Ν"},
    {"LATIN": "O", "CYRILLIC": "О", "GREEK": "Ο"}, {"LATIN": "P", "CYRILLIC": "Р", "GREEK": "Ρ"},
    {"LATIN": "S", "CYRILLIC": "Ѕ"},               {"LATIN": "T", "CYRILLIC": "Т", "GREEK": "Τ"},
    {"LATIN": "X", "CYRILLIC": "Х", "GREEK": "Χ"}, {"LATIN": "Y", "CYRILLIC": "У", "GREEK": "Υ"},
    {"LATIN": "Z", "GREEK": "Ζ"},
    {"LATIN": "a", "CYRILLIC": "а"}, {"LATIN": "c", "CYRILLIC": "с"}, {"LATIN": "e", "CYRILLIC": "е"},
    {"LATIN": "i", "CYRILLIC": "і"}, {"LATIN": "j", "CYRILLIC": "ј"}, {"LATIN": "s", "CYRILLIC": "ѕ"},
    {"LATIN": "o", "CYRILLIC": "о", "GREEK": "ο"}, {"LATIN": "p", "CYRILLIC": "р", "GREEK": "ρ"},
    {"LATIN": "x", "CYRILLIC": "х", "GREEK": "χ"}, {"LATIN": "y", "CYRILLIC": "у"},
]


GROUP_OF = {ch: g for g in LOOKALIKE_GROUPS for ch in g.values()}


ALPHABETS = ("LATIN", "CYRILLIC", "GREEK")


WORD = re.compile(r"[^\W\d_]+")  # a run of letters (any script)


def alphabet(ch: str) -> str:
    name = unicodedata.name(ch, "")
    return next((a for a in ALPHABETS if name.startswith(a)), "")


def target_alphabet(word: str) -> str:
    """The alphabet a mixed word should be in, or '' to leave it alone."""
    letters = [(c, alphabet(c)) for c in word if alphabet(c)]
    if len({a for _, a in letters}) < 2:
        return ""                                   # one alphabet: nothing to fix
    unique = {a for c, a in letters if c not in GROUP_OF}
    if len(unique) == 1:
        return unique.pop()                         # rule a
    if len(unique) > 1:
        return ""                                   # rule c: a real misread
    counts = {}
    for _, a in letters:
        counts[a] = counts.get(a, 0) + 1
    ranked = sorted(counts.values(), reverse=True)
    if ranked[0] == ranked[1]:
        return ""                                   # rule c: tie
    return max(counts, key=counts.get)              # rule b


def fix_mixed_script(line: str) -> str:
    def repl(m):
        word = m.group(0)
        target = target_alphabet(word)
        if not target:
            return word
        return "".join(GROUP_OF[c].get(target, c) if c in GROUP_OF and alphabet(c) != target else c
                       for c in word)
    return WORD.sub(repl, line)


DIGIT_TO_LETTER = str.maketrans({"0": "O", "1": "I", "2": "Z", "5": "S", "6": "G", "8": "B"})


DNI = re.compile(r"\b(\d{8})(\d)\b")                        # 8 digits + a digit where a letter belongs


SUPPORT = re.compile(r"\b([A-Z][A-Z0-9]{2})(\d{6})\b")      # letter + 2 letter positions + 6 digits


def fix_spanish_numbers(line: str) -> str:
    def dni(m):
        letter = m.group(2).translate(DIGIT_TO_LETTER)
        return m.group(1) + letter if letter.isalpha() else m.group(0)

    def support(m):
        return m.group(1).translate(DIGIT_TO_LETTER) + m.group(2)

    return SUPPORT.sub(support, DNI.sub(dni, line))


def postprocess_lines(lines: list[str], country: str = "") -> list[str]:
    out = []
    for ln in lines:
        ln = fix_mixed_script(ln)
        if country.upper() == "ESP":
            ln = fix_spanish_numbers(ln)
        out.append(ln)
    return out
