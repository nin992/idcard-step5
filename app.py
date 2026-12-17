"""Read one ID card image from the command line.

    python app.py card.png                    country found automatically
    python app.py card.png --country SRB      a fixed country
    python app.py card.png --latin --json     plain Latin too; the whole result as JSON
    python app.py card.png --draw out.png     also save the card with its fields boxed
"""

import argparse
import json

from id_pipeline import CorrectText, ExtractFields, Pipeline, ReadText, load_image
from id_pipeline.viz import draw_fields, simple_fields


def make_pipeline(country="AUTO", latin=False, templates=None, engine=None) -> Pipeline:
    """The text steps in order. Pass the same engine to reuse the loaded PaddleOCR models."""
    return Pipeline([ReadText(country, engine=engine), CorrectText(latin=latin), ExtractFields(templates)])


def result(ctx) -> dict:
    """What a caller needs, ready for JSON."""
    return {"ok": ctx.ok, "error": ctx.error, "country": ctx.country, "country_detection": ctx.country_detection,
            "lines": ctx.lines, "text": ctx.text, "fields": ctx.fields, "fields_note": ctx.fields_note,
            "timings_ms": {k: round(v, 1) for k, v in ctx.timings_ms.items()}}


def kie_result(ctx) -> dict:
    """Only the extracted fields (KIE), without the OCR lines."""
    return {"ok": ctx.ok, "error": ctx.error, "country": ctx.country,
            "fields": ctx.fields, "fields_note": ctx.fields_note}


def main():
    ap = argparse.ArgumentParser(description="Read an ID card's printed text and fields.")
    ap.add_argument("image")
    ap.add_argument("--country", default="AUTO", help="AUTO (default) or ALB, ESP, EST, FIN, GRC, LVA, RUS, SRB, SVK")
    ap.add_argument("--latin", action="store_true", help="add plain Latin (ICAO) to every line")
    ap.add_argument("--json", action="store_true", help="print the whole result as JSON")
    ap.add_argument("--draw", metavar="OUT.png", help="save the card with its fields boxed")
    args = ap.parse_args()

    ctx = make_pipeline(args.country, args.latin).run(load_image(args.image), args.image)
    if args.json:
        print(json.dumps(result(ctx), ensure_ascii=False, indent=2))
    else:
        print(ctx.summary())
        for f in simple_fields(ctx):
            print(f"  {f['field']}: {f['value']}  ({f['confidence']})")
    if args.draw:
        draw_fields(ctx).save(args.draw)
        print(f"saved {args.draw}")


if __name__ == "__main__":
    main()