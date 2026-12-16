# Step 5: reading ID cards (visual-zone OCR + KIE)

Turns a picture of an ID card into its printed text and named fields, without LLMs.
Scope: IDNet ID-card layouts of 9 countries (ALB, ESP, EST, FIN, GRC, LVA, RUS, SRB, SVK). Runs locally.

Built as a pipeline of steps (the same structure as the crop project), so it can later run
after the crop and orientation steps.

```python
from id_pipeline import Pipeline, ReadText, CorrectText, ExtractFields, load_image

pipeline = Pipeline([ReadText("AUTO"), CorrectText(), ExtractFields()])
ctx = pipeline.run(load_image("card.png"), "card.png")
ctx.fields        # {"surname": {"value": "MARTÍN", "confidence": 0.99, ...}, ...}
print(ctx.summary())
```

Command line: `python app.py card.png` (`--country SRB`, `--latin`, `--json`, `--draw out.png`).

HTTP API (local only): `uvicorn api:app --host 127.0.0.1 --port 8000`, then open
http://127.0.0.1:8000/docs. `POST /read` takes the form fields `image` (file), `country`
(AUTO or a code), `latin` (true/false) and `draw` (true/false) and returns the same JSON as
`--json`, plus the boxed card as base64 PNG when `draw` is true; `POST /read/image` takes the
same fields and answers with the boxed card itself (PNG);
`GET /health` says whether it runs and whether the KIE templates were found.
Images are read in memory and never saved.

## Layout

```
app.py                     command line; make_pipeline() builds the steps in order
api.py                     HTTP API (FastAPI): POST /read, POST /read/image, GET /health
model_params/              kie_templates.json (copy it in; not on GitHub)
id_pipeline/
    pipeline.py            Pipeline, Step, StepError
    context.py             Context: everything known about one image; each step adds its fields
    io.py                  load_image, save_image
    steps/
        read_text.py       ReadText: PaddleOCR, reading order, AUTO country
        correct_text.py    CorrectText: correction rules, Spanish issue-date rescue, plain Latin
        extract_fields.py  ExtractFields: KIE, ISO dates, check digits, layout check
    viz/                   the algorithms the steps use
        ocr.py             OcrEngine: PaddleOCR models, reading order, country / alphabet choice
        config.py          countries and their PaddleOCR models
        country.py         country detection: MRZ, country names, field labels
        rules.py           look-alike letters, Spanish numbers
        rescue.py          darkness filter + Tesseract for the Spanish issue date
        latin.py           plain Latin (ICAO)
        kie.py             lines -> named fields, using the templates
        normalize.py       dates to ISO 8601, check digits
        display.py         readable field names, confidence, the card with its fields boxed
tests/                     python -m pytest -q
try_card.ipynb             read one image and show its fields
```

## The steps

1. **ReadText**: PaddleOCR finds and reads every text line; lines are sorted top-to-bottom, left-to-right.
   AUTO: the country is found (MRZ 2 points, name or field label 1 point); Russian and Greek
   cards are read again with their own model. Adds `country`, `ocr_lines`.
2. **CorrectText**: look-alike letters and Spanish numbers are fixed; a Spanish issue date hidden
   under the initials is recovered; optionally plain Latin. Adds `lines`, `text`.
3. **ExtractFields**: each field takes the closest line with the right format and length; dates
   become ISO, check digits are checked. Adds `fields`, `fields_note`.

A step that can't go on (no text found) raises `StepError`: the pipeline stops and
`ctx.failed_step` / `ctx.error` say why.
