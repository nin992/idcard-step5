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
    r = client.post("/read", files={"image": ("card.png", PNG, "image/png")}, data={"latin": "true", "full": "true"})
    body = r.json()
    assert r.status_code == 200 and body["ok"] and body["country"] == "ESP"
    assert [l["text"] for l in body["lines"]] == ["ESPANA", "GARCIA", "17 08 24"]
    assert body["lines"][1]["text_latin"] == "GARCIA"
    r = client.post("/read", files={"image": ("card.png", PNG, "image/png")}, data={"country": "esp", "full": "true"})
    assert r.status_code == 200 and r.json()["country_detection"] == {"mode": "chosen by user"}


def test_bad_requests(client, monkeypatch):
    png = {"image": ("card.png", PNG, "image/png")}
    assert client.post("/read", files=png, data={"country": "XYZ"}).status_code == 400
    assert client.post("/read", files={"image": ("a.pdf", b"%PDF-1.7", "application/pdf")}).status_code == 400
    assert client.post("/read").status_code == 422                                  # no image at all
    monkeypatch.setattr(api, "MAX_UPLOAD_BYTES", 10)
    assert client.post("/read", files=png).status_code == 413


def test_fields_only_by_default(client):
    body = client.post("/read", files={"image": ("card.png", PNG, "image/png")}).json()
    assert set(body) == {"ok", "error", "country", "fields", "fields_note"}


def test_only_json_no_picture(client):
    r = client.post("/read", files={"image": ("card.png", PNG, "image/png")}, data={"draw": "true"})
    assert r.headers["content-type"] == "application/json" and "image_png_base64" not in r.json()
    assert client.post("/read/image", files={"image": ("card.png", PNG, "image/png")}).status_code == 404


def test_no_text_is_an_answer_not_an_error(client, monkeypatch):
    monkeypatch.setattr(api.engine, "ocr", lambda image, lang: [])
    body = client.post("/read", files={"image": ("card.png", PNG, "image/png")}).json()
    assert body["ok"] is False and body["error"] == "no text found on the document"

