"""IDCardReader: the whole pipeline, with the OCR replaced by made-up readings."""
import sys
import types

from idcard import IDCardReader, PADDLE_COUNTRY_LANG
from conftest import FakeOCR, lines

SPAIN = ["DOCUMENTO NACIONALDEIDENTIDAD", "MARTÍN", "ESPANA", "22 04 2028", "22409292R"]


def reader(ocr, **kw):
    return IDCardReader(templates=kw.pop("templates", {}), ocr=ocr, **kw)


def test_chosen_country_rules_scores_and_latin(card):
    ocr = FakeOCR({"ru": [{"text": "AHTOHOBИЧ", "score": 0.97, "box": [(10, 10), (90, 10), (90, 30), (10, 30)]},
                          {"text": "САМАРА", "score": 0.6, "box": [(10, 50), (90, 50), (90, 70), (10, 70)]}]})
    res = reader(ocr).read(card, "rus", latin=True)
    first, second = res["lines"]
    assert ocr.calls == ["ru"] and res["country"] == "RUS" and res["detection"] == {"mode": "chosen by user"}
    assert (first["text"], first["text_raw"], first["changed_by_rules"]) == ("АНТОНОВИЧ", "AHTOHOBИЧ", True)
    assert first["text_latin"] == "ANTONOVICH" and first["box"][0] == [10, 10]
    assert second["low_confidence"] and res["low_confidence_lines"] == 1
    assert res["text"] == "АНТОНОВИЧ\nСАМАРА" and res["timing_ms"]["ocr_reads"] == 1


def test_spanish_rescue_only_when_the_date_is_missing(card):
    asked = []

    def rescue(gray, latest_year):
        asked.append(latest_year)
        return "22 04 23"
    res = reader(FakeOCR({"*": ["22 04 2028", "MO123"]}), rescue=rescue).read(card, "ESP")
    last = res["lines"][-1]
    assert asked == [2028] and last["text"] == "22 04 23" and last["box"] is None
    assert last["source"].startswith("issue-date rescue")
    res = reader(FakeOCR({"*": ["17 08 24"]}), rescue=rescue).read(card, "ESP")
    assert asked == [2028] and res["line_count"] == 1                     # date already read: no rescue


def test_other_choices_use_the_model_without_country_rules(card):
    ocr = FakeOCR({"*": ["iBRAHiMOV", "512099511"]})
    res = reader(ocr, rescue=lambda g, y: "22 04 23").read(card, "other_latin")
    assert ocr.calls == [PADDLE_COUNTRY_LANG["EST"]]
    assert [l["text"] for l in res["lines"]] == ["iBRAHiMOV", "512099511"]   # no Spanish rule, no rescue


def test_auto_mode(card):
    cases = [  # (readings per model, expected country, models run)
        ({"et": SPAIN}, "ESP", ["et"]),                                              # Latin model: one pass
        ({"et": ["HELLENIC REPUBLIC"], "el": ["ΕΛΛΗΝΙΚΗ ΔΗΜΟΚΡΑΤΙΑ", "ΚΟMΟTHΝΗ"]}, "GRC", ["et", "el"]),
        ({"et": ["POCCNNCKAR"], "ru": ["РОССИЙСКАЯ ФЕДЕРАЦИЯ", "AHTOHOBИЧ"]}, "RUS", ["et", "ru"]),
        ({"et": ["NAME", "SMITH"]}, "OTHER_LATIN", ["et", "ru", "el"]),             # nothing found: fall back
    ]
    for readings, country, models in cases:
        ocr = FakeOCR(readings)
        res = reader(ocr, rescue=lambda g, y: None).read(card, None)
        assert (res["country"], ocr.calls) == (country, models), country
        assert res["detection"]["mode"] == "automatic"


def test_auto_mode_chooses_an_alphabet_without_a_country(card):
    # a Russian card with no country name and no MRZ: the Cyrillic reading has many
    # Cyrillic-only letters and a higher score, so it is chosen
    def ocr(path, lang):
        texts, score = {"et": (["BORISOV", "MYK"], 0.80), "ru": (["БОРИСОВ", "МУЖ", "Дата", "Пол"], 0.97),
                        "el": (["BORISOV"], 0.70)}[lang]
        return lines(*texts, score=score)
    res = reader(ocr).read(card)
    assert res["country"] == "OTHER_CYRILLIC" and res["detection"]["script_check"]["OTHER_CYRILLIC"]["unique_letters"] >= 5
    same = lambda path, lang: lines("NAME", "SMITH", score=0.99)                  # noqa: E731
    assert reader(same).read(card)["country"] == "OTHER_LATIN"                    # no Cyrillic letters: stays Latin


def test_paddle_models_shared_and_fast_mode(monkeypatch, card):
    made = []

    class PaddleOCR:
        def __init__(self, lang, **kw):
            made.append((lang, kw.get("text_det_limit_side_len")))

        def predict(self, path):
            return [{"rec_texts": ["X", " "], "rec_scores": [0.9, 0.5], "rec_polys": [[(0, 0), (1, 0), (1, 1), (0, 1)]] * 2}]
    monkeypatch.setitem(sys.modules, "paddleocr", types.SimpleNamespace(PaddleOCR=PaddleOCR))
    r = IDCardReader(templates={})
    for lang in ["es", "sq", "lv", "et", "ru", "ru"]:
        assert [l["text"] for l in r.read_lines(card, lang)] == ["X"]             # empty text dropped
    assert made == [("et", None), ("ru", None)]                                   # 7 Latin codes -> one model
    IDCardReader(templates={}, detect_max_side=1280).read_lines(card, "es")
    assert made[-1] == ("et", 1280)


def test_fields_in_the_answer(card):
    templates = {"ESP": {
        "surname": {"matched": 10, "x": 0.4167, "y": 0.25, "formats": {"A": 10}},          # line 1 of the fake OCR
        "birthday": {"matched": 10, "x": 0.4167, "y": 0.75, "formats": {"99 99 9999": 10}},  # line 2
        "card_num": {"matched": 10, "x": 0.1, "y": 0.95, "formats": {"99999999A": 10}},       # not on these cards
        "issue_date": {"matched": 0, "formats": {"99 99 99": 10}}}}
    ocr = FakeOCR({"*": [{"text": "GARCIA", "score": 0.99, "box": [(10, 10), (90, 10), (90, 30), (10, 30)]},
                         {"text": "29 11 1991", "score": 0.99, "box": [(10, 50), (90, 50), (90, 70), (10, 70)]}]})
    res = reader(ocr, templates=templates, rescue=lambda g, y: "22 04 23").read(card, "ESP")
    f = res["fields"]
    assert f["surname"]["value"] == "GARCIA"
    assert f["birthday"] == {"value": "29 11 1991", "confidence": 0.99, "line": 2, "format_ok": True, "iso": "1991-11-29"}
    assert f["issue_date"]["value"] == "22 04 23" and f["issue_date"]["confidence"] is None     # from the rescue
    assert "learned" in res["fields_note"]

    no_templates = reader(ocr).read(card, "ESP")
    assert no_templates["fields"] == {} and "kie_templates.json" in no_templates["fields_note"]
    other = reader(ocr, templates=templates).read(card, "OTHER_LATIN")
    assert other["fields"] == {} and "OTHER_LATIN" in other["fields_note"]
    passport = reader(FakeOCR({"*": ["SPECIMEN"]}), templates=templates).read(card, "ESP")   # 1 of 3 fields: not this layout
    assert passport["fields"] == {} and "doesn't match" in passport["fields_note"]
