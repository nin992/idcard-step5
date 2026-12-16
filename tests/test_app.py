"""app.py: the pipeline it builds and the JSON answer."""
import json

from app import make_pipeline, result
from id_pipeline.viz import OcrEngine
from conftest import lines


def test_pipeline_order_and_json_answer(card):
    engine = OcrEngine(ocr=lambda image, lang: lines("ESPANA", "GARCIA", "29 11 1991"))
    pipeline = make_pipeline("AUTO", latin=True, templates={}, engine=engine)
    assert [s.name for s in pipeline.steps] == ["read_text", "correct_text", "extract_fields"]
    ctx = pipeline.run(card)
    answer = json.loads(json.dumps(result(ctx), ensure_ascii=False))       # everything is JSON-ready
    assert answer["ok"] and answer["country"] == "ESP" and answer["lines"][1]["text_latin"] == "GARCIA"
    assert answer["fields"] == {} and list(answer["timings_ms"]) == ["read_text", "correct_text", "extract_fields"]
