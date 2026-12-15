"""IDCardReader: the whole pipeline in one class.

    reader = IDCardReader()
    answer = reader.read("card.png")          # country recognised automatically
    answer["fields"]                          # {"surname": {"value": ..., "confidence": ...}}

Steps: 1 OCR (PaddleOCR)  2 reading order  3 country (AUTO)  4 correction rules
5 Spanish issue-date rescue  6 plain Latin (optional)  7 KIE fields."""

import tempfile
import threading
import time
from pathlib import Path

from .config import CHOICES, GENERAL_CHOICES, LOW_SCORE, SHARED_LATIN, check_country
from .country import detect_country, script_evidence
from .kie import KIE_TEMPLATES_PATH, extract_fields, layout_matches, load_templates
from .latin import to_latin
from .normalize import finish_fields
from .rescue import load_gray, rescue_date, rescue_short_date, valid_short_dates
from .rules import postprocess_lines


# ----------------------------------------------------------- reading order
def reading_order(lines: list[dict]) -> list[dict]:
    """Sort top-to-bottom, then left-to-right. Boxes whose centres are within
    half a line height of each other count as the same row."""
    if not lines:
        return []

    def centre_y(l):
        return sum(y for _, y in l["box"]) / 4 #gives vertical center of box

    def height(l):
        ys = [y for _, y in l["box"]]
        return max(ys) - min(ys) #calculates height of box

    rows, current = [], [] #holds finished rows and current rows we are filling right now
    for l in sorted(lines, key=centre_y): #sorts all centers of boxes from biggest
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


def _model_key(lang: str) -> str:
    return "et" if lang in SHARED_LATIN else lang


def _same_model(a: str, b: str) -> bool:
    return a == b or (a in SHARED_LATIN and b in SHARED_LATIN)


class IDCardReader:
    """Reads an ID card image into its text lines and named fields.

    templates: the KIE templates (a dict, or the path of kie_templates.json;
               None = results/kie_templates.json, {} = no fields)
    ocr:       (image_path, lang) -> [{text, score, box}]; default PaddleOCR.
               Tests pass a function that returns made-up lines.
    rescue:    the darkness-filter reader of the Spanish issue date.
    detect_max_side: optional speed setting: run the text detector on a smaller
               copy of the image (longest side in pixels); check accuracy first."""

    def __init__(self, templates=None, ocr=None, rescue=rescue_short_date, detect_max_side: int | None = None):
        self.templates = templates if isinstance(templates, dict) else load_templates(templates or KIE_TEMPLATES_PATH)
        self.ocr = ocr or self._paddle
        self.rescue = rescue
        self.detect_max_side = detect_max_side
        self._models = {}                     # PaddleOCR models, loaded on first use
        self._lock = threading.Lock()         # the models are shared: one image at a time

    # ------------------------------------------------------------ the pipeline
    def read(self, image_path, country: str | None = None, latin: bool = False) -> dict:
        """country None or "AUTO" -> recognised from the card itself.
        Returns the JSON-ready answer: lines, text, named fields, timings."""
        image_path = Path(image_path)
        start = time.perf_counter()
        if country is None or str(country).strip().upper() in ("", "AUTO"):
            country, lines, detection = self._detect_country(image_path)            # steps 1-3
        else:
            country, detection = check_country(country), {"mode": "chosen by user"}
            lines = self.read_lines(image_path, CHOICES[country])                   # steps 1-2
        t_ocr = time.perf_counter()
        out = self._correct(lines, country, latin)                                  # steps 4 and 6
        out += self._rescue_date(image_path, lines, out, country, latin)            # step 5
        fields, note = self._fields(image_path, out, country)                       # step 7
        end = time.perf_counter()
        return {"country": country, "model_language": CHOICES[country], "line_count": len(out),
                "low_confidence_lines": sum(i["low_confidence"] for i in out),
                "lines": out, "text": "\n".join(i["text"] for i in out),
                "fields": fields, "fields_note": note, "detection": detection,
                "ms": round((end - start) * 1000, 1),
                "timing_ms": {"ocr": round((t_ocr - start) * 1000, 1),
                              "rules_and_rescue": round((end - t_ocr) * 1000, 1),
                              "ocr_reads": len(detection.get("models_run", [1]))}}

    def read_lines(self, image_path: Path, lang: str) -> list[dict]:
        """Steps 1-2: OCR with one model, lines in reading order."""
        with self._lock:
            return reading_order(self.ocr(image_path, lang))

    def warm_up(self, langs=None) -> None:
        """Load the PaddleOCR models now, so the first card is not slow."""
        from PIL import Image

        langs = langs or AUTO_PASSES
        with tempfile.TemporaryDirectory() as tmp:
            blank = Path(tmp) / "blank.png"
            Image.new("RGB", (320, 120), "white").save(blank)
            for lang in langs:
                t = time.perf_counter()
                print(f"loading model '{lang}' ...", end=" ", flush=True)
                self._paddle(blank, lang)
                print(f"{time.perf_counter() - t:.1f} s")

    # ------------------------------------------------------------ step 1: PaddleOCR
    def _paddle(self, image_path: Path, lang: str) -> list[dict]:
        """[{text, score, box}] where box = 4 (x, y) corners."""
        model = self._model(_model_key(lang))
        lines = []
        for res in model.predict(str(image_path)):
            for text, score, poly in zip(res["rec_texts"], res["rec_scores"], res["rec_polys"]):
                if text.strip():
                    lines.append({"text": text, "score": float(score),
                                  "box": [(float(x), float(y)) for x, y in poly]})
        return lines

    def _model(self, key: str):
        if key not in self._models:
            from paddleocr import PaddleOCR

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

    # ------------------------------------------------------------ step 3: country (AUTO mode)
    def _detect_country(self, image_path: Path) -> tuple[str, list, dict]:
        read, tried = {}, []                    # language -> lines, so no model reads twice
        for lang in AUTO_PASSES:
            read[lang] = self.read_lines(image_path, lang)
            tried.append(lang)
            found, evidence = detect_country([l["text"] for l in read[lang]])
            if found:
                want = CHOICES[found]
                have = next((l for l in read if _same_model(l, want)), None)
                if have is None:                # e.g. RUS found by the Latin pass: read again in Cyrillic
                    read[want] = self.read_lines(image_path, want)
                    tried.append(want)
                    have = want
                return found, read[have], {"mode": "automatic", "country": found,
                                           "evidence": evidence, "models_run": tried}
        # no country found: choose the alphabet whose model read the card most confidently
        choice, note, scores = self._choose_script(read)
        return choice, read[GENERAL_CHOICES[choice]], {
            "mode": "automatic", "country": None, "evidence": [], "models_run": tried,
            "script_check": scores, "note": note}

    @staticmethod
    def _choose_script(read: dict) -> tuple[str, str, dict]:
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

    # ------------------------------------------------------------ steps 4 and 6: rules, plain Latin
    @staticmethod
    def _correct(lines: list, country: str, latin: bool) -> list[dict]:
        fixed = postprocess_lines([l["text"] for l in lines], country)
        out = []
        for i, (l, f) in enumerate(zip(lines, fixed), 1):
            item = {"n": i, "text": f, "text_raw": l["text"], "score": round(l["score"], 3),
                    "changed_by_rules": f != l["text"], "low_confidence": l["score"] < LOW_SCORE,
                    "box": [[round(x), round(y)] for x, y in l["box"]], "source": "paddleocr"}
            if latin:
                item["text_latin"] = to_latin(f)
            out.append(item)
        return out

    # ------------------------------------------------------------ step 5: Spanish issue date
    def _rescue_date(self, image_path: Path, lines: list, out: list, country: str, latin: bool) -> list[dict]:
        fixed = [i["text"] for i in out]
        if country != "ESP" or valid_short_dates(" ".join(fixed)):
            return []
        gray = load_gray(image_path)
        date = rescue_date(gray, lines, fixed, self.rescue) if gray is not None else None
        if not date:
            return []
        item = {"n": len(out) + 1, "text": date, "text_raw": None, "score": None,
                "changed_by_rules": False, "low_confidence": False, "box": None,
                "source": "issue-date rescue (darkness filter + Tesseract)"}
        if latin:
            item["text_latin"] = date
        return [item]

    # ------------------------------------------------------------ step 7: KIE
    def _fields(self, image_path: Path, lines: list, country: str) -> tuple[dict, str]:
        """Named fields, and a note saying why when there are none."""
        if not self.templates:
            return {}, "no KIE templates: copy kie_templates.json into the idcard folder"
        if country not in self.templates:
            return {}, f"no KIE positions for {country}: fields are only extracted for " \
                       f"{', '.join(sorted(self.templates))}"
        from PIL import Image

        with Image.open(image_path) as im:
            size = im.size
        fields = finish_fields(extract_fields(lines, size, country, self.templates), country)
        ok, found, expected = layout_matches(fields, country, self.templates)
        if not ok:
            return {}, (f"this document doesn't match the learned {country} ID-card layout (only {found} of "
                        f"{expected} fields found): KIE only knows the IDNet ID-card layouts, not passports or "
                        "other document types")
        return ({name: {k: v for k, v in f.items() if k != "distance"} for name, f in fields.items()},
                "fields found by position on this country's card layout (learned from IDNet cards)")
