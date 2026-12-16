from ..pipeline import Step, StepError
from ..viz.config import CHOICES, check_country
from ..viz.ocr import OcrEngine, is_auto


class ReadText(Step):
    """Reads: image (the input picture), or document with source="document" (after a crop step).
    Adds: text_image, country, ocr_model, country_detection, ocr_lines.

    PaddleOCR finds and reads every text line (text, score, box); the lines are sorted
    top-to-bottom, left-to-right. country="AUTO" finds the country on the document itself
    (MRZ 2 points, country name or field label 1 point); Russian and Greek documents are then
    read again with their own model. A fixed country ("ESP", "RUS", ...) reads with its model once.

    engine: share one OcrEngine between ReadText steps (e.g. one per country), so each
            PaddleOCR model is loaded once.
    source: "image" reads the input picture as it is (IDNet cards are already cropped and
            upright); "document" reads the flat, upright document a crop step has made.
    """

    name = "read_text"

    def __init__(self, country="AUTO", source="image", engine=None, detect_max_side=None):
        if source not in ("document", "image"):
            raise ValueError(f"source must be 'document' or 'image', not {source!r}")
        self.country = "AUTO" if is_auto(country) else check_country(country)   # a wrong code fails here, at build time
        self.source = source
        self.engine = engine or OcrEngine(detect_max_side=detect_max_side)

    def run(self, ctx):
        image = ctx.document if self.source == "document" else ctx.image
        if image is None:
            raise StepError("no document in context: run a crop step first, or use ReadText(source='image')")
        country, lines, detection = self.engine.read(image, self.country)
        ctx.text_image = image
        ctx.country, ctx.ocr_model, ctx.country_detection = country, CHOICES[country], detection
        ctx.ocr_lines = lines
        if not lines:
            raise StepError("no text found on the document")
