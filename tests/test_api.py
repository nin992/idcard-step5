"""The HTTP API, with the OCR replaced by made-up readings. Needs fastapi, python-multipart
and httpx installed; skipped otherwise."""
import cv2
import numpy as np
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
pytest.importorskip("multipart")
from fastapi.testclient import TestClient                        # noqa: E402

import api                                                       # noqa: E402
from conftest import lines                                       # noqa: E402

PNG = cv2.imencode(".png", np.full((80, 120, 3), 255, np.uint8))[1].tobytes()


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(api.engine, "ocr", lambda image, lang: lines("ESPANA", "GARCIA", "17 08 24"))
    api._pipelines.clear()
    return TestClient(api.app)


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and "AUTO" in body["countries"] and "ESP" in body["countries"]


def test_read_an_image(client):
    r = client.post("/read", files={"image": ("card.png", PNG, "image/png")}, data={"latin": "true"})
    body = r.json()
    assert r.status_code == 200 and body["ok"] and body["country"] == "ESP"
    assert [l["text"] for l in body["lines"]] == ["ESPANA", "GARCIA", "17 08 24"]
    assert body["lines"][1]["text_latin"] == "GARCIA"
    r = client.post("/read", files={"image": ("card.png", PNG, "image/png")}, data={"country": "esp"})
    assert r.status_code == 200 and r.json()["country_detection"] == {"mode": "chosen by user"}


def test_bad_requests(client, monkeypatch):
    png = {"image": ("card.png", PNG, "image/png")}
    assert client.post("/read", files=png, data={"country": "XYZ"}).status_code == 400
    assert client.post("/read", files={"image": ("a.pdf", b"%PDF-1.7", "application/pdf")}).status_code == 400
    assert client.post("/read").status_code == 422                                  # no image at all
    monkeypatch.setattr(api, "MAX_UPLOAD_BYTES", 10)
    assert client.post("/read", files=png).status_code == 413


def test_no_text_is_an_answer_not_an_error(client, monkeypatch):
    monkeypatch.setattr(api.engine, "ocr", lambda image, lang: [])
    body = client.post("/read", files={"image": ("card.png", PNG, "image/png")}).json()
    assert body["ok"] is False and body["error"] == "no text found on the document"


def test_boxed_picture_as_png_and_inside_the_json(client):
    png = {"image": ("card.png", PNG, "image/png")}
    r = client.post("/read/image", files=png)
    assert r.status_code == 200 and r.headers["content-type"] == "image/png"
    picture = cv2.imdecode(np.frombuffer(r.content, np.uint8), cv2.IMREAD_COLOR)
    assert picture.shape[0] == 80 and picture.shape[1] > 120               # the card, with the field list beside it
    body = client.post("/read", files=png, data={"draw": "true"}).json()
    import base64
    assert base64.b64decode(body["image_png_base64"]) == r.content
    assert "image_png_base64" not in client.post("/read", files=png).json()     # only when asked
    assert client.post("/read/image", files=png, data={"country": "XYZ"}).status_code == 400
