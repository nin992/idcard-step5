"""id_pipeline - read an ID card image into its printed text and named fields (step 5).

    from id_pipeline import Pipeline, ReadText, CorrectText, ExtractFields, load_image

    pipeline = Pipeline([ReadText("AUTO"), CorrectText(), ExtractFields()])
    ctx = pipeline.run(load_image("card.png"), "card.png")
    ctx.fields        # {"surname": {"value": "MARTÃN", "confidence": 0.99, ...}, ...}

Files:
    pipeline.py   Pipeline, Step, StepError: runs the steps in order on one Context
    context.py    Context: everything known about one image (each step adds its fields)
    io.py         load_image, save_image
    steps/        ReadText, CorrectText, ExtractFields
    viz/          the algorithms the steps use (OCR, country, rules, rescue, KIE, dates)
"""

from .context import Context                                   # noqa: F401
from .io import decode_image, load_image, save_image                         # noqa: F401
from .pipeline import Pipeline, Step, StepError                # noqa: F401
from .steps import CorrectText, ExtractFields, ReadText        # noqa: F401
