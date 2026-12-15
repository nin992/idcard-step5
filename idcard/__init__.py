"""idcard - read an ID card image into its printed text and named fields (step 5).

    from idcard import IDCardReader
    reader = IDCardReader()
    answer = reader.read("card.png")      # country recognised automatically
    answer["fields"]                      # {"surname": {"value": "MARTÍN", "confidence": 0.99}, ...}

Modules, in pipeline order:
    reader      IDCardReader: the whole pipeline (OCR, reading order, then the steps below)
    config      countries and their PaddleOCR models
    country     country detection (AUTO mode)
    rules       correction rules (look-alike letters, Spanish numbers)
    rescue      Spanish issue-date rescue (darkness filter + Tesseract)
    latin       plain Latin (ICAO transliteration)
    kie         lines -> named fields, using kie_templates.json
    normalize   dates to ISO, check digits
    display     readable field names, confidence, the card with its fields labelled
"""

from .reader import IDCardReader                                  # noqa: F401
from .config import *                                             # noqa: F401,F403
from .country import *                                            # noqa: F401,F403
from .display import confidence_text, draw_fields, field_name, simple_fields   # noqa: F401
from .kie import *                                                # noqa: F401,F403
from .latin import *                                              # noqa: F401,F403
from .normalize import *                                          # noqa: F401,F403
from .reader import reading_order                                 # noqa: F401
from .rescue import *                                             # noqa: F401,F403
from .rules import *                                              # noqa: F401,F403
