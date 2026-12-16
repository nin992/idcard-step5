"""PaddleOCR with the reading order and the automatic country (AUTO mode).

    engine = OcrEngine()
    country, lines, detection = engine.read(document_bgr, "AUTO")

One engine keeps the PaddleOCR models it has loaded, so build it once and share it."""

import threading
import time

import numpy as np

from .config import CHOICES, GENERAL_CHOICES, SHARED_LATIN, check_country
from .country import detect_country, script_evidence


def reading_order(lines: list[dict]) -> list[dict]:
    """Sort top-to-bottom, then left-to-right. Boxes whose centres are within
    half a line height of each other count as the same row."""
    if not lines:
        return []

    def centre_y(l):
        return sum(y for _, y in l["box"]) / 4

    def height(l):
        ys = [y for _, y in l["box"]]
        return max(ys) - min(ys)

    rows, current = [], []
    for l in sorted(lines, key=centre_y):
        if current and abs(centre_y(l) - centre_y(current[0])) > max(height(current[0]), 1) / 2:
            rows.append(current)
            current = []
        current.append(l)
    rows.append(current)
    return [l for row in rows for l in sorted(row, key=lambda l: min(x for x, _ in l["box"]))]


# automatic mode reads with the Latin model first (most cards print the country in
# Latin letters or English, and the MRZ is always Latin), then Cyrillic, then Greek
AUTO_PASSES = [GENERAL_CHOICES["OTHER_LATIN"], GENERAL_CHOICES["OTHER_CYRILLIC"], GENERAL_CHOICES["OTHER_GREEK"]]
MIN_UNIQUE_LETTERS = 5      # a non-Latin reading must contain this many Cyrillic/Greek-only letters
MIN_CONF_GAIN = 0.03        # ... and be this much more confident than the Latin reading


def model_key(lang: str) -> str:
    """All Latin-script codes load the same model: store it once, under one key."""
    return "et" if lang in SHARED_LATIN else lang


def same_model(a: str, b: str) -> bool:
    return a == b or (a in SHARED_LATIN and b in SHARED_LATIN)


def is_auto(country) -> bool:
    return country is None or str(country).strip().upper() in ("", "AUTO")


class OcrEngine:
    """PaddleOCR models (loaded on first use) + reading order + AUTO country.

    ocr:             (image_bgr, lang) -> [{text, score, box}]; default PaddleOCR.
                     Tests pass a function that returns made-up lines.
    detect_max_side: optional speed setting: run the text detector on a smaller
                     copy of the image (longest side in pixels); check accuracy first."""

    def __init__(self, ocr=None, detect_max_side: int | None = None):
        self.ocr = ocr or self._paddle
        self.detect_max_side = detect_max_side
        self._models = {}                     # PaddleOCR models, loaded on first use
        self._lock = threading.Lock()         # the models are shared: one image at a time

    def read(self, image: np.ndarray, country="AUTO") -> tuple[str, list, dict]:
        """(country, lines in reading order, how the country was found)."""
        if is_auto(country):
            return self._detect_country(image)
        country = check_country(country)
        return country, self.read_lines(image, CHOICES[country]), {"mode": "chosen by user"}

    def read_lines(self, image: np.ndarray, lang: str) -> list[dict]:
        """OCR with one model, lines in reading order."""
        with self._lock:
            return reading_order(self.ocr(image, lang))

    def warm_up(self, langs=None) -> None:
        """Load the PaddleOCR models now, so the first document is not slow."""
        blank = np.full((120, 320, 3), 255, np.uint8)
        for lang in langs or AUTO_PASSES:
            t = time.perf_counter()
            print(f"loading model '{lang}' ...", end=" ", flush=True)
            self._paddle(blank, lang)
            print(f"{time.perf_counter() - t:.1f} s")

    # ------------------------------------------------------------ PaddleOCR
    def _paddle(self, image: np.ndarray, lang: str) -> list[dict]:
        """[{text, score, box}] where box = 4 (x, y) corners. image: BGR array, as OpenCV loads it."""
        model = self._model(model_key(lang))
        lines = []
        for res in model.predict(image):
            for text, score, poly in zip(res["rec_texts"], res["rec_scores"], res["rec_polys"]):
                if text.strip():
                    lines.append({"text": text, "score": float(score),
                                  "box": [(float(x), float(y)) for x, y in poly]})
        return lines

    def _model(self, key: str):
        if key not in self._models:
            from paddleocr import PaddleOCR

            # the document is already flat and upright (the earlier steps), so PaddleOCR's own
            # orientation and unwarping models are switched off
            base = dict(lang=key, use_doc_orientation_classify=False,
                        use_doc_unwarping=False, use_textline_orientation=False)
            model = None
            if self.detect_max_side:
                try:
                    model = PaddleOCR(**base, text_det_limit_side_len=self.detect_max_side,
                                      text_det_limit_type="max")
                except (TypeError, ValueError) as e:    # an installed version without these options
                    print(f"fast mode not available in this PaddleOCR version ({e}); using normal mode")
            self._models[key] = model or PaddleOCR(**base)
        return self._models[key]

    # ------------------------------------------------------------ AUTO: country, else alphabet
    def _detect_country(self, image: np.ndarray) -> tuple[str, list, dict]:
        read, tried = {}, []                    # language -> lines, so no model reads twice
        for lang in AUTO_PASSES:
            read[lang] = self.read_lines(image, lang)
            tried.append(lang)
            found, evidence = detect_country([l["text"] for l in read[lang]])
            if found:
                want = CHOICES[found]
                have = next((l for l in read if same_model(l, want)), None)
                if have is None:                # e.g. RUS found by the Latin pass: read again in Cyrillic
                    read[want] = self.read_lines(image, want)
                    tried.append(want)
                    have = want
                return found, read[have], {"mode": "automatic", "country": found,
                                           "evidence": evidence, "models_run": tried}
        # no country found: choose the alphabet whose model read the document most confidently
        choice, note, scores = choose_script(read)
        return choice, read[GENERAL_CHOICES[choice]], {
            "mode": "automatic", "country": None, "evidence": [], "models_run": tried,
            "script_check": scores, "note": note}


def choose_script(read: dict) -> tuple[str, str, dict]:
    """read: {lang: lines} for the 3 AUTO models. A Cyrillic/Greek reading wins only with
    enough letters of its own and clearly more confidence than the Latin reading."""
    latin_conf, _ = script_evidence(read[GENERAL_CHOICES["OTHER_LATIN"]], "latin")
    scores = {"OTHER_LATIN": {"confidence": latin_conf}}
    best = None
    for choice, alphabet in (("OTHER_CYRILLIC", "cyrillic"), ("OTHER_GREEK", "greek")):
        conf, unique = script_evidence(read[GENERAL_CHOICES[choice]], alphabet)
        scores[choice] = {"confidence": conf, "unique_letters": unique}
        if unique >= MIN_UNIQUE_LETTERS and conf >= latin_conf + MIN_CONF_GAIN:
            if best is None or conf > scores[best]["confidence"]:
                best = choice
    if best:
        return best, f"country not recognised; {best.split('_')[1].lower()} script chosen " \
                     "(most confident reading); no country rules", scores
    return "OTHER_LATIN", "country not recognised: general Latin reading, no country rules", scores
