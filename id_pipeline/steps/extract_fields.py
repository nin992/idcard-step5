from ..pipeline import Step, StepError
from ..viz.kie import KIE_TEMPLATES_PATH, extract_fields, layout_matches, load_templates
from ..viz.normalize import finish_fields


class ExtractFields(Step):
    """Reads: lines, country, text_image (from ReadText and CorrectText).
    Adds: fields ({"surname": {value, confidence, line, format_ok, iso?, check?}}), fields_note.

    KIE by position: each field takes the line closest to where it sat on this country's
    learning cards (as a fraction of the document size), if its format and length fit.
    Dates get an ISO 8601 copy; ID numbers with a known check digit are checked.
    No fields (with fields_note saying why) is not a failure: the text is still there.

    templates: path of kie_templates.json (default model_params/kie_templates.json),
               or the templates as a dict (tests); {} = no fields.
    """

    name = "extract_fields"

    def __init__(self, templates=None):
        self.templates = templates if isinstance(templates, dict) else load_templates(templates or KIE_TEMPLATES_PATH)

    def run(self, ctx):
        if ctx.lines is None:
            raise StepError("no corrected lines in context: run CorrectText first")
        ctx.fields, ctx.fields_note = self.find(ctx.lines, ctx.text_image, ctx.country)

    def find(self, lines: list, image, country: str) -> tuple[dict, str]:
        if not self.templates:
            return {}, "no KIE templates: put kie_templates.json in model_params"
        if country not in self.templates:
            return {}, f"no KIE positions for {country}: fields are only extracted for " \
                       f"{', '.join(sorted(self.templates))}"
        size = (image.shape[1], image.shape[0])                       # (width, height)
        fields = finish_fields(extract_fields(lines, size, country, self.templates), country)
        ok, found, expected = layout_matches(fields, country, self.templates)
        if not ok:
            return {}, (f"this document doesn't match the learned {country} ID-card layout (only {found} of "
                        f"{expected} fields found): KIE only knows the IDNet ID-card layouts, not passports or "
                        "other document types")
        return ({name: {k: v for k, v in f.items() if k != "distance"} for name, f in fields.items()},
                "fields found by position on this country's card layout (learned from IDNet cards)")
