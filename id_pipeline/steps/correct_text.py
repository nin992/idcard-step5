from ..pipeline import Step, StepError
from ..viz.config import LOW_SCORE
from ..viz.latin import to_latin
from ..viz.rescue import rescue_date, rescue_short_date, to_gray, valid_short_dates
from ..viz.rules import postprocess_lines


class CorrectText(Step):
    """Reads: ocr_lines, country, text_image (from ReadText).
    Adds: lines (corrected, one dict per line), text (all lines joined).

    1. Correction rules: look-alike Latin/Cyrillic/Greek letters inside one word; on Spanish
       cards, digits read in letter positions (0->O, 1->I, 2->Z, 5->S, 6->G, 8->B).
    2. Spanish cards whose issue date was not read (it is printed under the holder's initials):
       the date is read again with only the darkest pixels kept, by Tesseract, and added as a line.
    3. latin=True: each line also gets text_latin (ICAO plain Latin).

    rescue: the darkness-filter reader of the Spanish issue date (tests pass a fake one).
    """

    name = "correct_text"

    def __init__(self, latin=False, rescue=rescue_short_date):
        self.latin = latin
        self.rescue = rescue

    def run(self, ctx):
        if ctx.ocr_lines is None or ctx.country is None:
            raise StepError("no OCR lines in context: run ReadText first")
        out = self.correct(ctx.ocr_lines, ctx.country)
        out += self.rescue_line(ctx.text_image, ctx.ocr_lines, out, ctx.country)
        ctx.lines = out
        ctx.text = "\n".join(l["text"] for l in out)

    def correct(self, lines: list, country: str) -> list[dict]:
        fixed = postprocess_lines([l["text"] for l in lines], country)
        out = []
        for i, (l, f) in enumerate(zip(lines, fixed), 1):
            item = {"n": i, "text": f, "text_raw": l["text"], "score": round(l["score"], 3),
                    "changed_by_rules": f != l["text"], "low_confidence": l["score"] < LOW_SCORE,
                    "box": [[round(x), round(y)] for x, y in l["box"]], "source": "paddleocr"}
            if self.latin:
                item["text_latin"] = to_latin(f)
            out.append(item)
        return out

    def rescue_line(self, image, lines: list, out: list, country: str) -> list[dict]:
        """[the rescued issue-date line], or [] when not Spanish, already read, or not found."""
        fixed = [l["text"] for l in out]
        if country != "ESP" or image is None or valid_short_dates(" ".join(fixed)):
            return []
        date = rescue_date(to_gray(image), lines, fixed, self.rescue)
        if not date:
            return []
        item = {"n": len(out) + 1, "text": date, "text_raw": None, "score": None,
                "changed_by_rules": False, "low_confidence": False, "box": None,
                "source": "issue-date rescue (darkness filter + Tesseract)"}
        if self.latin:
            item["text_latin"] = date
        return [item]
