"""viz - reading the document's visual zone: its printed text and named fields (step 5).

The pipeline steps that use it are in id_pipeline/steps: ReadText, CorrectText, ExtractFields.

Modules:
    ocr         OcrEngine: PaddleOCR models, reading order, AUTO country
    config      countries and their PaddleOCR models
    country     country detection (MRZ, country names, field labels)
    rules       correction rules (look-alike letters, Spanish numbers)
    rescue      Spanish issue-date rescue (darkness filter + Tesseract)
    latin       plain Latin (ICAO transliteration)
    kie         lines -> named fields, using model_params/kie_templates.json
    normalize   dates to ISO, check digits
    display     readable field names, confidence, the document with its fields labelled
"""

from .config import *                                             # noqa: F401,F403
from .country import *                                            # noqa: F401,F403
from .display import confidence_text, draw_fields, field_name, simple_fields   # noqa: F401
from .kie import *                                                # noqa: F401,F403
from .latin import *                                              # noqa: F401,F403
from .normalize import *                                          # noqa: F401,F403
from .ocr import OcrEngine, reading_order                         # noqa: F401
from .rescue import *                                             # noqa: F401,F403
from .rules import *                                              # noqa: F401,F403
