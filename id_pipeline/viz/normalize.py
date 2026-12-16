"""Dates to ISO 8601 and check digits of national numbers (step 6: parse and validate)."""

import datetime as dt
import re

from .latin import to_latin


# Dates on the 9 countries' cards: 22-04-2023 (ALB), 22 04 2023 and 22 04 23 (ESP),
# 22.04.2023 (EST, FIN, RUS, SRB, SVK), 22.04.2023. (LVA), 22 ΑΠΡ 23 (GRC, month as a
# word). All become ISO 8601: 2023-04-22.
DATE_FIELDS = {"birthday": "birth", "issue_date": "issue", "expire_date": "expiry"}
NUMERIC_DATE = re.compile(r"(?<!\d)(\d{1,2})[ .\-/](\d{1,2})[ .\-/](\d{4}|\d{2})(?!\d)")
COMPACT_DATE = re.compile(r"(?<!\d)(\d{2})[ .\-/]?(\d{2})[ .\-/]?(\d{4})(?!\d)")   # 29 111991, 29111991
WORD_DATE = re.compile(r"(?<!\d)(\d{1,2})[ .\-/]?([^\W\d_]{3,5})[ .\-/]?(\d{4}|\d{2})(?!\d)")
# month words in plain Latin (Greek via to_latin: ΑΠΡ -> APR, ΙΟΥΝ -> IOYN), first letters
MONTHS = {"JAN": 1, "IAN": 1, "FEB": 2, "FEV": 2, "MAR": 3, "APR": 4, "MAY": 5, "MAI": 5,
          "JUN": 6, "IOYN": 6, "IOUN": 6, "JUL": 7, "IOYL": 7, "IOUL": 7, "AUG": 8, "AYG": 8,
          "AVG": 8, "SEP": 9, "OCT": 10, "OKT": 10, "NOV": 11, "NOE": 11, "DEC": 12, "DEK": 12}


def _month(word: str) -> int | None:
    w = to_latin(word)
    for n in (4, 3):
        if w[:n] in MONTHS:
            return MONTHS[w[:n]]
    return None


def _full_year(yy: int, kind: str, today=None) -> int:
    """2-digit year -> 4 digits. A birth date can't be in the future; issue and expiry
    dates on a card in use are this century."""
    today = today or dt.date.today()
    if kind == "birth":
        return 2000 + yy if 2000 + yy <= today.year else 1900 + yy
    return 2000 + yy


def parse_date(text: str, kind: str = "issue", today=None) -> str | None:
    """'22.04.2023.' -> '2023-04-22'; None if no real calendar date is found."""
    for m in NUMERIC_DATE.finditer(text):
        d, mo, y = m.groups()
        iso = _iso(int(d), int(mo), y, kind, today)
        if iso:
            return iso
    for m in COMPACT_DATE.finditer(text):                # spaces lost by the OCR
        iso = _iso(int(m.group(1)), int(m.group(2)), m.group(3), kind, today)
        if iso:
            return iso
    for m in WORD_DATE.finditer(text):
        d, word, y = m.groups()
        mo = _month(word)
        iso = _iso(int(d), mo, y, kind, today) if mo else None
        if iso:
            return iso
    return None


def _iso(d: int, mo: int, y: str, kind: str, today) -> str | None:
    year = int(y) if len(y) == 4 else _full_year(int(y), kind, today)
    try:
        return dt.date(year, mo, d).isoformat()
    except ValueError:                                # 31.02., month 13 ...
        return None


# Check digits of national numbers printed on the cards. Each returns the value with the
# correct check character, or None if the value does not have the right shape.
DNI_LETTERS = "TRWAGMYFPDXBNJZSQVHLCKE"


def dni_expected(value: str) -> str | None:
    """Spain, DNI: 8 digits + letter = DNI_LETTERS[number mod 23]."""
    m = re.fullmatch(r"(\d{8})([A-Z0-9])", value.replace(" ", ""))
    return m.group(1) + DNI_LETTERS[int(m.group(1)) % 23] if m else None


def estonia_expected(value: str) -> str | None:
    """Estonia, isikukood: 11 digits, last = weighted sum mod 11 (two weight rounds)."""
    v = value.replace(" ", "")
    if not re.fullmatch(r"\d{11}", v):
        return None
    digits = [int(c) for c in v[:10]]
    for weights in ([1, 2, 3, 4, 5, 6, 7, 8, 9, 1], [3, 4, 5, 6, 7, 8, 9, 1, 2, 3]):
        r = sum(a * b for a, b in zip(digits, weights)) % 11
        if r < 10:
            return v[:10] + str(r)
    return v[:10] + "0"


def serbia_expected(value: str) -> str | None:
    """Serbia, JMBG: 13 digits, last = 11 - (weighted sum mod 11); 10 or 11 -> 0."""
    v = value.replace(" ", "")
    if not re.fullmatch(r"\d{13}", v):
        return None
    s = sum(int(c) * w for c, w in zip(v[:12], [7, 6, 5, 4, 3, 2] * 2))
    k = 11 - s % 11
    return v[:12] + str(0 if k > 9 else k)


def latvia_expected(value: str) -> str | None:
    """Latvia, personas kods DDMMYY-XNNNC: C = (1101 - weighted sum) mod 11 (mod 10).
    New-style codes starting with 32 have no check digit: returned unchanged."""
    m = re.fullmatch(r"(\d{6})-?(\d{5})", value.replace(" ", ""))
    if not m:
        return None
    v = m.group(1) + m.group(2)
    if v.startswith("32"):
        return f"{m.group(1)}-{m.group(2)}"
    s = sum(int(c) * w for c, w in zip(v[:10], [1, 6, 3, 7, 9, 10, 5, 8, 4, 2]))
    c = (1101 - s) % 11 % 10
    return f"{m.group(1)}-{v[6:10]}{c}"


def slovakia_expected(value: str) -> str | None:
    """Slovakia, rodné číslo YYMMDD/NNNC: the 10-digit number is divisible by 11
    (if the first 9 digits mod 11 is 10, the check digit is 0)."""
    m = re.fullmatch(r"(\d{6})/?(\d{4})", value.replace(" ", ""))
    if not m:
        return None
    nine = int(m.group(1) + m.group(2)[:3])
    c = nine % 11 % 10
    return f"{m.group(1)}/{m.group(2)[:3]}{c}"


CHECKS = {("ESP", "card_num"): dni_expected, ("EST", "personal_num"): estonia_expected,
          ("SRB", "personal_num"): serbia_expected, ("LVA", "personal_num"): latvia_expected,
          ("SVK", "personal_num"): slovakia_expected}


def check_number(value: str, country: str, field: str) -> dict | None:
    """{'valid': bool, 'expected': value with the right check character} or None when
    this field has no check (or the value has the wrong shape)."""
    rule = CHECKS.get((country, field))
    expected = rule(value) if rule else None
    if expected is None:
        return None
    return {"valid": expected.replace(" ", "") == value.replace(" ", ""), "expected": expected}


def finish_fields(fields: dict, country: str, today=None) -> dict:
    """Add 'iso' to date fields and 'check' to numbers that carry a check digit."""
    for field, f in fields.items():
        if field in DATE_FIELDS:
            f["iso"] = parse_date(f["value"], DATE_FIELDS[field], today)
        check = check_number(f["value"], country, field)
        if check:
            f["check"] = check
    return fields
