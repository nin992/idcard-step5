# Step 5: reading ID cards (visual-zone OCR + KIE)

Turns a picture of an ID card into its printed text and named fields, without LLMs.
Scope: IDNet ID-card layouts of 9 countries (ALB, ESP, EST, FIN, GRC, LVA, RUS, SRB, SVK). Runs locally.

```python
from idcard import IDCardReader

reader = IDCardReader()                  # loads kie_templates.json; OCR models load on the first card
answer = reader.read("card.png")         # country recognised automatically, or reader.read("card.png", "SRB")
answer["fields"]                         # {"surname": {"value": "MARTÍN", "confidence": 0.99}, ...}
```

## Files

| File | What it does |
| --- | --- |
| `idcard/reader.py` | **`IDCardReader`**: runs every step in order (`read`) |
| `idcard/config.py` | countries and their PaddleOCR language models |
| `idcard/country.py` | country detection (AUTO mode): MRZ, country names, field labels |
| `idcard/rules.py` | correction rules: look-alike letters, Spanish numbers |
| `idcard/rescue.py` | Spanish issue-date rescue: darkness filter + Tesseract |
| `idcard/latin.py` | plain Latin (ICAO transliteration) |
| `idcard/kie.py` | KIE: OCR lines → named fields, using the templates |
| `idcard/normalize.py` | dates to ISO 8601, check digits |
| `idcard/display.py` | readable field names, confidence, the card with its fields labelled |
| `idcard/kie_templates.json` | the KIE templates (copy yours here once) |
| `tests/` | `python -m pytest step5 -q` |
| `try_card.ipynb` | read one image and show its fields |

## Steps inside `IDCardReader.read`

1. PaddleOCR finds and reads every text line (text, box, confidence).
2. The lines are sorted top-to-bottom, left-to-right.
3. AUTO mode: the country is found (MRZ 2 points, name or field label 1 point); Russian and Greek cards are read again with their own model.
4. Correction rules fix look-alike letters and Spanish numbers.
5. Spanish cards: a hidden issue date is recovered with the darkness filter.
6. Optional: plain Latin.
7. KIE: each field takes the closest line with the right format and length; dates become ISO, check digits are checked.
