"""Showing a result: names, confidence, and the labelled picture."""
import numpy as np

from id_pipeline.context import Context
from id_pipeline.viz import draw_fields, field_name, simple_fields
from conftest import box


def test_only_what_is_on_the_card():
    ctx = Context(image=np.zeros((80, 120, 3), np.uint8), country="ESP", fields={
        "surname": {"value": "GARCIA", "confidence": 0.994, "iso": None},
        "card_num": {"value": "12345678Z", "confidence": 0.9, "check": {"valid": True}},
        "issue_date": {"value": "22 04 23", "confidence": None, "iso": "2023-04-22"}})
    assert simple_fields(ctx) == [{"field": "Surname", "value": "GARCIA", "confidence": "99%"},
                                  {"field": "DNI number", "value": "12345678Z", "confidence": "90%"},
                                  {"field": "Date of issue", "value": "22 04 23", "confidence": "rescued"}]
    assert field_name("card_num", "SRB") == "Document number" and field_name("new_field") == "New field"


def test_drawing_uses_the_document_read():
    document = np.full((80, 120, 3), 255, np.uint8)
    ctx = Context(image=np.zeros((400, 600, 3), np.uint8), text_image=document, country="ESP",
                  lines=[{"text": "GARCIA", "box": box(10, 10, 90, 30)}],
                  fields={"surname": {"value": "GARCIA", "confidence": 0.99, "line": 1}})
    picture = draw_fields(ctx)
    assert picture.size[1] == 80 and picture.size[0] > 120            # the document, with the list beside it
    failed = Context(image=np.zeros((40, 60, 3), np.uint8), error="no text found on the document")
    assert draw_fields(failed).size[1] == 40                          # nothing read: the photo and the reason
