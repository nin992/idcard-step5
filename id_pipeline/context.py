from dataclasses import dataclass, field
from typing import Optional

import numpy as np


@dataclass
class Context:
    """Everything the pipeline knows about one image. Steps only ADD to it; nothing is removed.

    Every field a step may write is listed here, so a typo fails immediately and
    everyone can see what exists. Add new fields here when a new step is added.
    """

    # --- input ---
    image: np.ndarray                                  # BGR photo, as stored (no EXIF rotation)
    image_path: Optional[str] = None

    # --- crop steps (not in this project yet) ---
    document: Optional[np.ndarray] = None              # upright flat document, when a crop step has made one

    # --- ReadText (VIZ: PaddleOCR + reading order + country) ---
    text_image: Optional[np.ndarray] = None            # the BGR picture the text was read from (document or photo)
    country: Optional[str] = None                      # "ESP" ... or "OTHER_LATIN" / "OTHER_CYRILLIC" / "OTHER_GREEK"
    ocr_model: Optional[str] = None                    # PaddleOCR language code used, e.g. "es", "ru", "el"
    country_detection: Optional[dict] = None           # how the country was found, which models ran
    ocr_lines: Optional[list] = None                   # [{text, score, box}] as read, in reading order

    # --- CorrectText (correction rules, Spanish issue-date rescue, plain Latin) ---
    lines: Optional[list] = None                       # [{n, text, text_raw, score, low_confidence, box, source, ...}]
    text: Optional[str] = None                         # all corrected lines joined, one per row

    # --- ExtractFields (KIE) ---
    fields: Optional[dict] = None                      # {"surname": {value, confidence, line, format_ok, iso?, check?}}
    fields_note: Optional[str] = None                  # why there are no fields, or how they were found

    # --- bookkeeping, filled by the Pipeline ---
    timings_ms: dict = field(default_factory=dict)     # step name -> milliseconds
    failed_step: Optional[str] = None
    error: Optional[str] = None
    error_kind: Optional[str] = None                   # "step" = the photo can't be processed, "internal" = a bug

    @property
    def ok(self) -> bool:
        return self.failed_step is None

    def summary(self) -> str:
        lines = [f"image: {self.image_path or 'array'} {self.image.shape[1]}x{self.image.shape[0]}"]
        if self.country is not None:
            lines.append(f"country: {self.country} (OCR model '{self.ocr_model}')")
        if self.lines is not None:
            lines.append(f"text lines: {len(self.lines)}")
        if self.fields is not None:
            lines.append(f"fields: {len(self.fields)}" + ("" if self.fields else f" ({self.fields_note})"))
        for name, ms in self.timings_ms.items():
            lines.append(f"  {name}: {ms:.0f} ms")
        lines.append("status: OK" if self.ok else f"status: FAILED at {self.failed_step}: {self.error}")
        return "\n".join(lines)
