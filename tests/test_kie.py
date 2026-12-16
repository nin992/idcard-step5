"""KIE: picking each field's line; dates to ISO; check digits."""
import datetime as dt

from id_pipeline.viz import check_number, cut_value, extract_fields, finish_fields, parse_date, slovakia_expected, value_shape
from id_pipeline.viz.kie import _plausible
from conftest import centred

TEMPLATES = {"ESP": {
    "surname": {"matched": 10, "x": 0.30, "y": 0.20, "formats": {"A": 10}, "length": [3, 9]},
    "birthday": {"matched": 10, "x": 0.30, "y": 0.50, "formats": {"99 99 9999": 10}, "length": [10, 10]},
    "issue_date": {"matched": 0, "formats": {"99 99 99": 10}}}}


def line(text, cx=None, cy=None, source="paddleocr", score=0.9):
    return {"text": text, "box": centred(cx, cy) if cx is not None else None, "source": source, "score": score}


def pick(found, country="ESP", templates=TEMPLATES):
    return extract_fields(found, (1000, 1000), country, templates)


def test_value_shape():
    for value, shape in [("22 04 23", "99 99 99"), ("22409292R", "99999999A"), ("MARTÍN", "A"),
                         ("12 ΜΑΡ 90", "99 A 99"), ("22.04.2023.", "99.99.9999.")]:
        assert value_shape(value) == shape


def test_picks_the_right_line():
    got = pick([line("SURNAME", 300, 160), line("GARCIA", 300, 200), line("MO123", 300, 480), line("29 11 1991", 300, 520)])
    assert got["surname"]["value"] == "GARCIA"             # not the label just above it
    assert got["birthday"]["value"] == "29 11 1991"        # the date-shaped line wins over 'MO123'
    assert list(got) == ["surname", "birthday"]            # fields come in reading order
    assert pick([line("GARCIA", 900, 900)]) == {}         # nothing near the learned position
    assert pick([line("GARCIA", 300, 200)], country="OTHER_LATIN") == {}


def test_each_line_once_and_spanish_issue_date_from_the_rescue():
    two = {"ESP": {"surname": {"matched": 1, "x": 0.3, "y": 0.2, "formats": {"A": 1}},
                   "second_surname": {"matched": 1, "x": 0.3, "y": 0.22, "formats": {"A": 1}}}}
    assert list(pick([line("GARCIA", 300, 200)], templates=two)) == ["surname"]
    got = pick([line("GARCIA", 300, 200), line("22 04 23", source="issue-date rescue")])
    assert got["issue_date"]["value"] == "22 04 23" and got["issue_date"]["confidence"] is None


def test_wrong_kinds_of_line_are_never_taken():
    date_field = {"SVK": {"expire_date": {"matched": 10, "x": 0.5, "y": 0.5, "formats": {"99.99.9999": 10}}}}
    assert extract_fields([line("Specriay", 500, 500)], (1000, 1000), "SVK", date_field) == {}   # a signature
    got = extract_fields([line("01042015", 500, 500)], (1000, 1000), "SVK", date_field)
    assert got["expire_date"]["value"] == "01042015"                                            # spaces lost: still a date
    sex = {"FIN": {"gender": {"matched": 10, "x": 0.25, "y": 0.35, "formats": {"A": 10},
                              "part": "end", "words": 1, "length": [1, 1]}}}
    # the label is even closer to the learned position than the value, as on a real Finnish card
    finnish = [line("Sukupuoli", 250, 345), line("Kön (3)", 220, 360), line("M", 275, 360)]
    assert extract_fields(finnish, (1000, 1000), "FIN", sex)["gender"]["value"] == "M"          # not the label


def test_value_cut_from_a_line_with_its_label_and_plausible_lengths():
    assert cut_value("Kön (3) F", {"part": "end", "words": 1}) == "F"
    assert cut_value("4. Φύλο/Sex. M", {"part": "end", "words": 1}) == "M"
    assert cut_value("1. NAME ANA MARIA", {"part": "end", "words": 2}) == "ANA MARIA"
    assert cut_value("GARCIA LOPEZ", {}) == "GARCIA LOPEZ"
    t = {"formats": {"A": 5}, "length": [3, 8]}
    assert _plausible("GARCIALOPEZ", t) and not _plausible("GARCIALOPEZFERNANDEZ", t)
    assert not _plausible("(3)", t)                                     # a name needs letters


def test_dates_to_iso():
    today = dt.date(2026, 12, 14)
    for text, kind, iso in [("22-04-2023", "issue", "2023-04-22"), ("22 04 23", "issue", "2023-04-22"),
                            ("22.04.2023.", "issue", "2023-04-22"), ("12 ΑΠΡ 90", "birth", "1990-04-12"),
                            ("05 ΙΟΥΝ 24", "expiry", "2024-06-05"), ("29 111991", "birth", "1991-11-29"),
                            ("01.02.1990 -123A", "birth", "1990-02-01"),
                            ("01.01.30", "birth", "1930-01-01"), ("01.01.30", "expiry", "2030-01-01")]:
        assert parse_date(text, kind, today) == iso, text
    for impossible in ("31.02.2020", "12.13.2020", "MO123", "22409292", ""):
        assert parse_date(impossible, "issue", today) is None, impossible


def test_check_digits():
    assert check_number("22409292R", "ESP", "card_num") == {"valid": True, "expected": "22409292R"}
    assert check_number("22409292I", "ESP", "card_num") == {"valid": False, "expected": "22409292R"}
    assert check_number("ZEB666036", "ESP", "card_num") is None                 # wrong shape: no check
    for value, country in [("37605030299", "EST"), ("161175-19997", "LVA"), ("320000-00000", "LVA")]:
        assert check_number(value, country, "personal_num")["valid"], value     # published example numbers
    good = slovakia_expected("780123/4560")
    assert int(good.replace("/", "")) % 11 == 0
    assert slovakia_expected("780123/3549") == "780123/3540"                   # 9 digits mod 11 = 10 -> 0
    wrong = good[:-1] + str((int(good[-1]) + 1) % 10)
    assert not check_number(wrong, "SVK", "personal_num")["valid"]
    fields = finish_fields({"birthday": {"value": "29 11 1991"}, "card_num": {"value": "22409292I"},
                            "surname": {"value": "MARTÍN"}}, "ESP", dt.date(2026, 12, 14))
    assert fields["birthday"]["iso"] == "1991-11-29" and fields["card_num"]["check"]["expected"] == "22409292R"
    assert "iso" not in fields["surname"] and "check" not in fields["surname"]
