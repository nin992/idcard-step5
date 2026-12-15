"""Shared test helpers. No PaddleOCR or Tesseract is needed: the OCR is replaced by
functions that return made-up lines. All names and numbers are fictional (or
strings PaddleOCR read on synthetic IDNet cards)."""
import sys
from pathlib import Path

import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))     # step5/ (idcard, evaluation, evaluate.py)


def box(x0, y0, x1, y1):
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def centred(cx, cy, w=100, h=20):
    return box(cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)


def lines(*texts, score=0.95):
    """Lines one below the other, 40 px apart."""
    return [{"text": t, "score": score, "box": box(10, 10 + 40 * i, 90, 30 + 40 * i)} for i, t in enumerate(texts)]


class FakeOCR:
    """OCR whose lines depend on the language model; remembers which models were asked for."""

    def __init__(self, by_lang: dict, score: float = 0.95):
        self.by_lang, self.score, self.calls = by_lang, score, []

    def __call__(self, path, lang):
        self.calls.append(lang)
        found = self.by_lang.get(lang, self.by_lang.get("*", []))
        return [dict(l) for l in found] if found and isinstance(found[0], dict) else lines(*found, score=self.score)


@pytest.fixture
def card(tmp_path):
    """A blank 120 x 80 image to 'read'."""
    p = tmp_path / "card.png"
    Image.new("RGB", (120, 80), "white").save(p)
    return p
