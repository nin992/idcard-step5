"""Spanish issue-date rescue: the date is printed under the holder's initials, so the
line is re-read with only its darkest pixels kept, by Tesseract with letters forbidden."""

import re
import string
from collections import Counter
from pathlib import Path

from .config import TESSERACT_CANDIDATES


# On Spanish cards the holder's initials (e.g. "MSL") are printed over the issue
# date, and PaddleOCR reads a mixture ("MO123"). The date digits are a little darker,
# so the line is re-read with only its darkest pixels kept (cut-offs 70..105) by
# Tesseract with letters forbidden. A short date DD MM YY is accepted only if at least
# 2 cut-offs agree, day/month are valid and the year is not after the card's latest
# 4-digit year (the expiry). Otherwise nothing is added.
SHORT_DATE = re.compile(r"(?<!\d)(\d{2}) (\d{2}) (\d{2})(?!\d)")


LONG_YEAR = re.compile(r"(?<!\d)\d{2}[ .\-/]\d{2}[ .\-/](\d{4})(?!\d)")


THRESHOLDS = range(70, 110, 5)


def valid_short_dates(text: str) -> list[str]:
    out = []
    for d, m, y in SHORT_DATE.findall(text):
        if 1 <= int(d) <= 31 and 1 <= int(m) <= 12:
            out.append(f"{d} {m} {y}")
    return out


def tesseract_digits(gray_mask) -> str:
    import pytesseract
    from PIL import Image

    for cmd in TESSERACT_CANDIDATES:
        if cmd and Path(cmd).exists():
            pytesseract.pytesseract.tesseract_cmd = cmd
            break
    # letters forbidden (a "digits and space" whitelist would need a space inside the
    # option, which pytesseract passes differently on Windows and Linux)
    return pytesseract.image_to_string(Image.fromarray(gray_mask),
                                       config=f"--psm 11 -c tessedit_char_blacklist={string.ascii_letters}")


def rescue_short_date(gray, latest_year: int | None = None, ocr=tesseract_digits,
                      thresholds=THRESHOLDS, min_votes: int = 2) -> str | None:
    """Most frequent valid short date over the darkness cut-offs, or None."""
    import numpy as np

    votes = Counter()
    for th in thresholds:
        mask = np.where(gray < th, 0, 255).astype(np.uint8)
        for date in set(valid_short_dates(ocr(mask))):
            if latest_year is None or 2000 + int(date[-2:]) <= latest_year:
                votes[date] += 1
    if not votes:
        return None
    (best, n), *rest = votes.most_common()
    if n < min_votes or (rest and rest[0][1] == n):
        return None                                   # too few votes, or a tie: don't guess
    return best


def latest_long_year(lines: list[str]) -> int | None:
    years = [int(y) for y in LONG_YEAR.findall(" ".join(lines))]
    return max(years) if years else None


def load_gray(path: Path):
    import cv2
    import numpy as np

    img = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    return None if img is None else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


DATE_LIKE = re.compile(r"^\d{2}[ .\-/]?\d{2}[ .\-/]?\d{2,4}$")


CLEAN_SPANISH = re.compile(r"^(\d{8}[A-Z]|[A-Z]{3}\d{6})$")       # DNI number, support number


def suspicious_lines(lines: list, fixed: list[str]) -> list:
    """Lines that contain digits but are not a clean value: where the overlapped
    issue date usually hides (e.g. '22MRP24', 'MO123')."""
    out = []
    for l, f in zip(lines, fixed):
        digits = sum(c.isdigit() for c in f)
        letters = sum(c.isalpha() for c in f)
        compact = f.replace(" ", "")
        if 2 <= digits <= 6 and letters >= 1 and len(compact) <= 12 \
                and not DATE_LIKE.match(f) and not CLEAN_SPANISH.match(compact):
            out.append(l)
    return out


def crop_box(gray, box, margin: float = 0.25):
    xs, ys = [p[0] for p in box], [p[1] for p in box]
    w, h = max(xs) - min(xs), max(ys) - min(ys)
    x0, x1 = int(max(0, min(xs) - margin * w)), int(min(gray.shape[1], max(xs) + margin * w))
    y0, y1 = int(max(0, min(ys) - margin * h)), int(min(gray.shape[0], max(ys) + margin * h))
    return gray[y0:y1, x0:x1]


def rescue_date(gray, lines: list, fixed: list[str], rescue):
    """Try the darkness filter on the suspicious lines first (small, fast);
    fall back to the whole card only if that finds nothing."""
    latest = latest_long_year(fixed)
    for l in suspicious_lines(lines, fixed):
        if not l.get("box"):
            continue                                  # text saved without boxes: no crop possible
        crop = crop_box(gray, l["box"])
        if crop.size and (date := rescue(crop, latest)):
            return date
    return rescue(gray, latest)
