"""Plain Latin: ICAO-style transliteration (accents removed, Cyrillic and Greek transliterated)."""

import unicodedata


# Latin letters with accents and Cyrillic: ICAO Doc 9303 Part 3, Section 6
# (single-letter options where ICAO offers two). Not in ICAO: Ə -> E, Greek letter
# by letter. The SAME function is applied to both sides when comparing, so only
# consistency matters. Information is lost on purpose: MARKOVIĆ = MARKOVIČ.
CYRILLIC = {
    "А": "A", "Б": "B", "В": "V", "Г": "G", "Д": "D", "Е": "E", "Ж": "ZH", "З": "Z",
    "И": "I", "К": "K", "Л": "L", "М": "M", "Н": "N", "О": "O", "П": "P", "Р": "R",
    "С": "S", "Т": "T", "У": "U", "Ф": "F", "Х": "KH", "Ц": "TS", "Ч": "CH", "Ш": "SH",
    "Щ": "SHCH", "Ъ": "IE", "Ы": "Y", "Ь": "", "Э": "E", "Ю": "IU", "Я": "IA",
    "Ђ": "D", "Ћ": "C", "Є": "IE", "Ѕ": "DZ", "І": "I", "Ј": "J", "Љ": "LJ", "Њ": "NJ",
    "Џ": "DZ", "Ґ": "G", "Ғ": "G", "Һ": "C",
}


GREEK = {
    "Α": "A", "Β": "V", "Γ": "G", "Δ": "D", "Ε": "E", "Ζ": "Z", "Η": "I", "Θ": "TH",
    "Ι": "I", "Κ": "K", "Λ": "L", "Μ": "M", "Ν": "N", "Ξ": "X", "Ο": "O", "Π": "P",
    "Ρ": "R", "Σ": "S", "Τ": "T", "Υ": "Y", "Φ": "F", "Χ": "CH", "Ψ": "PS", "Ω": "O",
}


LATIN_SPECIAL = {  # letters that do not decompose into base letter + accent
    "Ə": "E", "ß": "SS", "ẞ": "SS", "Æ": "AE", "Ø": "OE", "Œ": "OE", "Þ": "TH",
    "Ð": "D", "Đ": "D", "Ł": "L", "Ħ": "H", "Ŧ": "T", "Ŋ": "N", "Ĳ": "IJ",
}


def to_latin(text: str) -> str:
    """Upper-case plain-Latin form of `text`; digits and punctuation are kept."""
    out = []
    for ch in unicodedata.normalize("NFC", text):
        up = "ı".upper() if ch == "ı" else ch.upper()     # dotless ı -> I
        if up in LATIN_SPECIAL:
            out.append(LATIN_SPECIAL[up])
            continue
        # remove accents: Ć -> C + ´ -> C,  Й -> И + ˘ -> И,  Ά -> Α + ´ -> Α
        base = "".join(c for c in unicodedata.normalize("NFD", up) if unicodedata.category(c) != "Mn")
        for b in base:
            out.append(CYRILLIC.get(b, GREEK.get(b, b)))
    return "".join(out)
