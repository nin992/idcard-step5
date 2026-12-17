"""HTTP API: send an ID card image, get its text and fields back as JSON. Runs locally.

    uvicorn api:app --host 127.0.0.1 --port 8000

    GET  /health                 is it running, which countries, are the KIE templates there
    POST /read                   form fields: image (file), country (AUTO or a code), latin (true/false),
                                 full (false: only the fields; true: also the OCR lines and text)
    http://127.0.0.1:8000/docs   try it in the browser

Images are read in memory and never saved; nothing about them is logged.
Only use IDNet synthetic cards or mentor-approved images.
"""

import threading

from fastapi import FastAPI, File, Form, HTTPException, UploadFile

from app import kie_result, make_pipeline, result
from id_pipeline import decode_image
from id_pipeline.viz import KIE_TEMPLATES_PATH, SCOPE, BadInput, OcrEngine, check_country
from id_pipeline.viz.ocr import is_auto

MAX_UPLOAD_BYTES = 15 * 1024 * 1024        # 15 MB: bigger uploads are refused

app = FastAPI(title="ID card text reader", version="1.0",
              description="Visual-zone OCR and KIE for the IDNet ID-card layouts of 9 countries (no LLMs).")

engine = OcrEngine()                       # one set of PaddleOCR models, shared by every request
_pipelines = {}                            # (country, latin) -> Pipeline, built on first use
_pipelines_lock = threading.Lock()


def get_pipeline(country: str, latin: bool):
    """The pipeline for these settings; BadInput for an unknown country code."""
    key = ("AUTO" if is_auto(country) else check_country(country), bool(latin))
    with _pipelines_lock:
        if key not in _pipelines:
            _pipelines[key] = make_pipeline(key[0], key[1], engine=engine)
        return _pipelines[key]


@app.get("/health")
def health():
    return {"status": "ok", "countries": ["AUTO", *SCOPE], "kie_templates": KIE_TEMPLATES_PATH.exists()}


@app.post("/read")
def read(image: UploadFile = File(..., description="the card picture (PNG, JPEG, WebP, BMP or TIFF)"),
         country: str = Form("AUTO", description="AUTO or ALB, ESP, EST, FIN, GRC, LVA, RUS, SRB, SVK"),
         latin: bool = Form(False, description="also give each line in plain Latin (ICAO)"),
         full: bool = Form(False, description="false: only the fields (KIE); true: also every OCR line, the text and timings")):
    """The fields (KIE) as JSON; with full=true also the OCR lines and text. 400: wrong country or not an image. 413: file too big.
    500: a bug inside a step. 200 with "ok": false: the card could not be read (e.g. no text
    found), with the reason in "error"."""
    try:
        pipeline = get_pipeline(country, latin)
    except BadInput as e:
        raise HTTPException(status_code=400, detail=str(e))
    data = image.file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail=f"image larger than {MAX_UPLOAD_BYTES // (1024 * 1024)} MB")
    try:
        picture = decode_image(data)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    ctx = pipeline.run(picture, image.filename)
    if ctx.error_kind == "internal":
        raise HTTPException(status_code=500, detail=f"internal error in step {ctx.failed_step}: {ctx.error}")
    return result(ctx) if full else kie_result(ctx)