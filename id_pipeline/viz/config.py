"""Countries in scope and the PaddleOCR language model each one uses."""

import os


# PaddleOCR language code per country. All Latin-script codes load the same
# multilingual Latin model (PP-OCRv6 medium in this project's install);
# el = Greek model, ru = East-Slavic (Cyrillic) model.
PADDLE_COUNTRY_LANG = {"ALB": "sq", "ESP": "es", "EST": "et", "FIN": "fi", "GRC": "el",
                       "LVA": "lv", "RUS": "ru", "SRB": "rs_latin", "SVK": "sk"}
SCOPE = sorted(PADDLE_COUNTRY_LANG)
# Documents from other countries: the same models, without any country-specific rule.
GENERAL_CHOICES = {"OTHER_LATIN": "et", "OTHER_CYRILLIC": "ru", "OTHER_GREEK": "el"}
CHOICES = {**{c: PADDLE_COUNTRY_LANG[c] for c in SCOPE}, **GENERAL_CHOICES}
SHARED_LATIN = {"sq", "es", "et", "fi", "lv", "rs_latin", "sk"}
LOW_SCORE = 0.8

# Where Tesseract is (used only by the Spanish date rescue): TESSERACT_CMD
# environment variable, the Windows path used on the laptop, or "tesseract" on the PATH.
TESSERACT_CANDIDATES = [
    os.environ.get("TESSERACT_CMD", ""),
    r"C:\Users\NinoMiminoshvili\AppData\Local\Tesseract-OCR\tesseract.exe",
]


class BadInput(ValueError):
    """The request cannot be processed (wrong country, not an image, too big)."""


def check_country(country: str) -> str:
    c = (country or "").strip().upper()
    if c not in CHOICES:
        raise BadInput(f"unknown country '{country}'; use AUTO or one of {list(CHOICES)}")
    return c
