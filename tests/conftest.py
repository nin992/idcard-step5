"""Shared test helpers. No PaddleOCR, Tesseract or crop models are needed: the OCR is
replaced by functions that return made-up lines. All names and numbers are fictional
(or strings PaddleOCR read on synthetic IDNet cards)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))     # the repository root (id_pipeline)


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

    def __call__(self, image, lang):
        self.calls.append(lang)
        found = self.by_lang.get(lang, self.by_lang.get("*", []))
        return [dict(l) for l in found] if found and isinstance(found[0], dict) else lines(*found, score=self.score)


@pytest.fixture
def card():
    """A blank 120 x 80 BGR 'document', as the crop steps would give it."""
    return np.full((80, 120, 3), 255, np.uint8)
