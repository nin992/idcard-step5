"""Spanish issue-date rescue (the date under the printed initials)."""
import numpy as np

from id_pipeline.viz import crop_box, latest_long_year, rescue_date, rescue_short_date, suspicious_lines, valid_short_dates
from conftest import box


def test_short_dates_and_latest_year():
    assert valid_short_dates("29 11 1991 | 22 04 2028 | 22 04 23") == ["22 04 23"]
    assert valid_short_dates("45 13 23 | 2 0423") == []                    # impossible day/month, broken spacing
    assert latest_long_year(["29 11 1991", "22 04 2028"]) == 2028


def test_votes_over_darkness_levels():
    gray = np.arange(120, dtype=np.uint8).reshape(1, 120)        # dark pixels below cut-off t: exactly t

    def tesseract(answers):                                       # fake: reads the cut-off back from the mask
        return lambda mask: answers.get(int((mask == 0).sum()), "")

    cases = [({80: "22 04 23", 85: "22 04 23", 90: "22 04 23", 100: "2 0423"}, "22 04 23"),
             ({80: "22 04 23"}, None),                                            # 1 vote only
             ({80: "22 04 23", 85: "22 04 23", 90: "21 04 23", 95: "21 04 23"}, None),   # a tie
             ({80: "22 04 29", 85: "22 04 29"}, None)]                            # after the expiry year
    for answers, expected in cases:
        assert rescue_short_date(gray, 2028, ocr=tesseract(answers)) == expected, answers


def test_suspicious_lines_crops_first_then_whole_card():
    found = [{"text": t, "score": 0.9, "box": box(10, 10, 60, 30)}
             for t in ["22 04 2028", "22MRP24", "LOZANO", "02972972V", "MO123"]]
    assert [l["text"] for l in suspicious_lines(found, [l["text"] for l in found])] == ["22MRP24", "MO123"]

    gray = np.zeros((100, 200), np.uint8)
    assert crop_box(gray, box(10, 10, 60, 30)).shape == (30, 72)
    sizes = []

    def rescue(image, latest, answer=None):
        sizes.append(image.shape)
        return answer
    one = [found[1]]
    assert rescue_date(gray, one, ["22MRP24", "22 12 2029"], lambda im, y: rescue(im, y, "22 12 24")) == "22 12 24"
    assert sizes == [(30, 72)]                                       # the crop was enough
    sizes.clear()
    assert rescue_date(gray, one, ["22MRP24"], rescue) is None
    assert sizes == [(30, 72), (100, 200)]                           # crop failed: whole card
    sizes.clear()
    rescue_date(gray, [{"text": "22MRP24", "box": None}], ["22MRP24"], rescue)
    assert sizes == [(100, 200)]                                     # no box saved: whole card only
