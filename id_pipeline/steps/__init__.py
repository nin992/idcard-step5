"""The pipeline steps, in the order they run."""

from .read_text import ReadText              # noqa: F401
from .correct_text import CorrectText        # noqa: F401
from .extract_fields import ExtractFields    # noqa: F401
