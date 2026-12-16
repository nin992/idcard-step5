"""ReadText -> CorrectText -> ExtractFields in the Pipeline, with the OCR replaced by made-up readings."""
import sys
import types

import numpy as np
import pytest

from id_pipeline.pipeline import Pipeline
from id_pipeline.steps.correct_text import CorrectText
from id_pipeline.steps.extract_fields import ExtractFields
from id_pipeline.steps.read_text import ReadText
from id_pipeline.viz import PADDLE_COUNTRY_LANG, BadInput, OcrEngine
from conftest import FakeOCR, lines

SPAIN = ["DOCUMENTO NACIONALDEIDENTIDAD", "MARTÍN", "ESPANA", "22 04 2028", "22409292R"]


def run(card, ocr, country="AUTO", latin=False, rescue=lambda gray, year: None, templates=None):
    steps = [ReadText(country, engine=OcrEngine(ocr=ocr)), CorrectText(latin=latin, rescue=rescue),
             ExtractFields(templates if templates is not None else {})]
    return Pipeline(steps).run(card)


def test_chosen_country_rules_scores_and_latin(card):
    ocr = FakeOCR({"ru": [{"text": "AHTOHOBИЧ", "score": 0.97, "box": [(10, 10), (90, 10), (90, 30), (10, 30)]},
                          {"text": "САМАРА", "score": 0.6, "box": [(10, 50), (90, 50), (90, 70), (10, 70)]}]})
    ctx = run(card, ocr, "rus", latin=True)
    first, second = ctx.lines
    assert ctx.ok and ocr.calls == ["ru"] and ctx.country == "RUS" and ctx.ocr_model == "ru"
    assert ctx.country_detection == {"mode": "chosen by user"}
    assert (first["text"], first["text_raw"], first["changed_by_rules"]) == ("АНТОНОВИЧ", "AHTOHOBИЧ", True)
    assert first["text_latin"] == "ANTONOVICH" and first["box"][0] == [10, 10]
    assert second["low_confidence"] and ctx.text == "АНТОНОВИЧ\nСАМАРА"
    assert ctx.text_image is card                                       # the input image was read
    assert list(ctx.timings_ms) == ["read_text", "correct_text", "extract_fields"]


def test_wrong_country_fails_when_the_step_is_built():
    with pytest.raises(BadInput):
        ReadText("AZE", engine=OcrEngine(ocr=FakeOCR({})))


def test_no_document_or_no_text_stops_the_pipeline(card):
    reader = ReadText(source="document", engine=OcrEngine(ocr=FakeOCR({"*": ["X"]})))
    ctx = Pipeline([reader, CorrectText()]).run(card)
    assert not ctx.ok and ctx.failed_step == "read_text" and ctx.error_kind == "step"
    assert "crop step" in ctx.error and "correct_text" not in ctx.timings_ms        # later steps did not run
    ctx = run(card, FakeOCR({"*": []}), "ESP")
    assert ctx.failed_step == "read_text" and ctx.error == "no text found on the document"


def test_document_from_a_crop_step_is_read_instead_of_the_photo(card):
    class Crop:
        name = "crop"

        def run(self, ctx):
            ctx.document = card
    reader = ReadText("ESP", source="document", engine=OcrEngine(ocr=FakeOCR({"*": ["X"]})))
    ctx = Pipeline([Crop(), reader]).run(np.zeros((400, 600, 3), np.uint8))
    assert ctx.ok and ctx.text_image is card


def test_spanish_rescue_only_when_the_date_is_missing(card):
    asked = []

    def rescue(gray, latest_year):
        asked.append((gray.ndim, latest_year))
        return "22 04 23"
    ctx = run(card, FakeOCR({"*": ["22 04 2028", "MO123"]}), "ESP", rescue=rescue)
    last = ctx.lines[-1]
    assert asked == [(2, 2028)] and last["text"] == "22 04 23" and last["box"] is None   # read in grayscale
    assert last["source"].startswith("issue-date rescue")
    ctx = run(card, FakeOCR({"*": ["17 08 24"]}), "ESP", rescue=rescue)
    assert len(asked) == 1 and len(ctx.lines) == 1                      # date already read: no rescue


def test_other_choices_use_the_model_without_country_rules(card):
    ocr = FakeOCR({"*": ["iBRAHiMOV", "512099511"]})
    ctx = run(card, ocr, "other_latin", rescue=lambda g, y: "22 04 23")
    assert ocr.calls == [PADDLE_COUNTRY_LANG["EST"]]
    assert [l["text"] for l in ctx.lines] == ["iBRAHiMOV", "512099511"]     # no Spanish rule, no rescue


def test_auto_mode(card):
    cases = [  # (readings per model, expected country, models run)
        ({"et": SPAIN}, "ESP", ["et"]),                                              # Latin model: one pass
        ({"et": ["HELLENIC REPUBLIC"], "el": ["ΕΛΛΗΝΙΚΗ ΔΗΜΟΚΡΑΤΙΑ", "ΚΟMΟTHΝΗ"]}, "GRC", ["et", "el"]),
        ({"et": ["POCCNNCKAR"], "ru": ["РОССИЙСКАЯ ФЕДЕРАЦИЯ", "AHTOHOBИЧ"]}, "RUS", ["et", "ru"]),
        ({"et": ["NAME", "SMITH"]}, "OTHER_LATIN", ["et", "ru", "el"]),             # nothing found: fall back
    ]
    for readings, country, models in cases:
        ocr = FakeOCR(readings)
        ctx = run(card, ocr)
        assert (ctx.country, ocr.calls) == (country, models), country
        assert ctx.country_detection["mode"] == "automatic"


def test_auto_mode_chooses_an_alphabet_without_a_country(card):
    # a Russian card with no country name and no MRZ: the Cyrillic reading has many
    # Cyrillic-only letters and a higher score, so it is chosen
    def ocr(image, lang):
        texts, score = {"et": (["BORISOV", "MYK"], 0.80), "ru": (["БОРИСОВ", "МУЖ", "Дата", "Пол"], 0.97),
                        "el": (["BORISOV"], 0.70)}[lang]
        return lines(*texts, score=score)
    ctx = run(card, ocr)
    assert ctx.country == "OTHER_CYRILLIC"
    assert ctx.country_detection["script_check"]["OTHER_CYRILLIC"]["unique_letters"] >= 5
    assert run(card, lambda image, lang: lines("NAME", "SMITH", score=0.99)).country == "OTHER_LATIN"


def test_paddle_models_shared_get_the_array_and_fast_mode(monkeypatch, card):
    made, given = [], []

    class PaddleOCR:
        def __init__(self, lang, **kw):
            made.append((lang, kw.get("text_det_limit_side_len")))

        def predict(self, image):
            given.append(image)
            return [{"rec_texts": ["X", " "], "rec_scores": [0.9, 0.5], "rec_polys": [[(0, 0), (1, 0), (1, 1), (0, 1)]] * 2}]
    monkeypatch.setitem(sys.modules, "paddleocr", types.SimpleNamespace(PaddleOCR=PaddleOCR))
    engine = OcrEngine()
    for lang in ["es", "sq", "lv", "et", "ru", "ru"]:
        assert [l["text"] for l in engine.read_lines(card, lang)] == ["X"]       # empty text dropped
    assert made == [("et", None), ("ru", None)]                                 # 7 Latin codes -> one model
    assert all(g is card for g in given)                                        # the array itself, no file
    OcrEngine(detect_max_side=1280).read_lines(card, "es")
    assert made[-1] == ("et", 1280)


def test_fields(card):
    templates = {"ESP": {
        "surname": {"matched": 10, "x": 0.4167, "y": 0.25, "formats": {"A": 10}},          # line 1 of the fake OCR
        "birthday": {"matched": 10, "x": 0.4167, "y": 0.75, "formats": {"99 99 9999": 10}},  # line 2
        "card_num": {"matched": 10, "x": 0.1, "y": 0.95, "formats": {"99999999A": 10}},       # not on these cards
        "issue_date": {"matched": 0, "formats": {"99 99 99": 10}}}}
    ocr = FakeOCR({"*": [{"text": "GARCIA", "score": 0.99, "box": [(10, 10), (90, 10), (90, 30), (10, 30)]},
                         {"text": "29 11 1991", "score": 0.99, "box": [(10, 50), (90, 50), (90, 70), (10, 70)]}]})
    ctx = run(card, ocr, "ESP", templates=templates, rescue=lambda g, y: "22 04 23")
    f = ctx.fields
    assert ctx.ok and f["surname"]["value"] == "GARCIA"
    assert f["birthday"] == {"value": "29 11 1991", "confidence": 0.99, "line": 2, "format_ok": True, "iso": "1991-11-29"}
    assert f["issue_date"]["value"] == "22 04 23" and f["issue_date"]["confidence"] is None     # from the rescue
    assert "learned" in ctx.fields_note

    no_templates = run(card, ocr, "ESP")
    assert no_templates.ok and no_templates.fields == {} and "model_params" in no_templates.fields_note
    other = run(card, ocr, "OTHER_LATIN", templates=templates)
    assert other.fields == {} and "OTHER_LATIN" in other.fields_note
    passport = run(card, FakeOCR({"*": ["SPECIMEN"]}), "ESP", templates=templates)   # 1 of 3 fields: not this layout
    assert passport.ok and passport.fields == {} and "doesn't match" in passport.fields_note


def test_summary_lists_the_text_results(card):
    ctx = run(card, FakeOCR({"*": SPAIN}))
    s = ctx.summary()
    assert "country: ESP (OCR model 'es')" in s and "text lines: 5" in s and "status: OK" in s
