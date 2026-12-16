"""Showing a result: readable field names, confidence, and the document with its fields labelled.
Both functions take the pipeline's Context (after ExtractFields)."""

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


# Fonts that contain accented Latin (Ć, ə), Greek and Cyrillic; Sylfaen also has Georgian.
FONT_CANDIDATES = [
    r"C:\Windows\Fonts\segoeui.ttf",
    r"C:\Windows\Fonts\arial.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
]


GEORGIAN_FONTS = [r"C:\Windows\Fonts\sylfaen.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]


def find_font(text: str = "") -> str | None:
    georgian = any("\u10a0" <= ch <= "\u10ff" for ch in text)
    for f in (GEORGIAN_FONTS if georgian else FONT_CANDIDATES):
        if Path(f).exists():
            return f
    return None


def load_font(size: int, text: str = ""):
    path = find_font(text)
    return ImageFont.truetype(path, size) if path else ImageFont.load_default()


# one colour per field, in a fixed order (colour-blind-friendly categorical set)
FIELD_COLOURS = [(37, 125, 224), (244, 114, 48), (0, 184, 148), (210, 142, 5), (226, 77, 139),
                 (0, 138, 23), (111, 87, 230), (139, 87, 42), (0, 145, 199), (180, 40, 40)]


# how each field is called on the card (IDNet's names are technical)
FIELD_NAMES = {
    "surname": "Surname", "second_surname": "Second surname", "surname_greek": "Surname (Greek)",
    "given_name": "Given name", "given_name_greek": "Given name (Greek)", "patronymic_name": "Patronymic",
    "birthday": "Date of birth", "issue_date": "Date of issue", "expire_date": "Date of expiry",
    "card_num": "Document number", "card_num1": "Document number", "card_num2": "Document number 2",
    "personal_num": "Personal number", "place_of_birth": "Place of birth",
    "place_of_birth_greek": "Place of birth (Greek)", "place_of_birth_english": "Place of birth",
    "gender": "Sex", "country": "Nationality", "country_code": "Nationality (code)",
    "issue_authority": "Issuing authority", "issue_authority_line1": "Issuing authority",
    "issue_authority_line2": "Issuing authority (line 2)", "place_of_residence_line1": "Address",
    "place_of_residence_line2": "Address (line 2)", "height": "Height",
}


SPANISH_NAMES = {"personal_num": "Support number (IDESP)", "card_num": "DNI number"}


def field_name(field: str, country: str = "") -> str:
    if country == "ESP" and field in SPANISH_NAMES:
        return SPANISH_NAMES[field]
    return FIELD_NAMES.get(field, field.replace("_", " ").capitalize())


def confidence_text(f: dict) -> str:
    """'99%', or 'rescued' for the Spanish issue date found by the rescue."""
    return f"{100 * f['confidence']:.0f}%" if f.get("confidence") is not None else "rescued"


def simple_fields(ctx) -> list[dict]:
    """Only what is printed on the document: field, value, confidence."""
    return [{"field": field_name(name, ctx.country), "value": f["value"], "confidence": confidence_text(f)}
            for name, f in (ctx.fields or {}).items()]


def draw_fields(ctx) -> Image.Image:
    """The document the text was read from, each field boxed in its colour and named, and
    next to it the list of fields with their values and confidence."""
    picture = next(p for p in (ctx.text_image, ctx.document, ctx.image) if p is not None)
    img = Image.fromarray(picture[:, :, ::-1].copy() if picture.ndim == 3 else picture).convert("RGB")  # BGR -> RGB
    w, h = img.size
    fields = ctx.fields or {}
    font = load_font(max(16, h // 30), " ".join(f["value"] for f in fields.values()))
    small = load_font(max(13, h // 42))
    panel_w = max(int(w * 0.6), 460)
    canvas = Image.new("RGB", (w + panel_w, h), "white")
    canvas.paste(img, (0, 0))
    d = ImageDraw.Draw(canvas)
    y = 24
    if not fields:
        d.text((w + 20, y), ctx.fields_note or ctx.error or "no fields", fill=(150, 0, 0), font=small)
    for k, (name, f) in enumerate(fields.items()):
        colour = FIELD_COLOURS[k % len(FIELD_COLOURS)]
        label = field_name(name, ctx.country)
        box = ctx.lines[f["line"] - 1]["box"] if f.get("line") and ctx.lines else None
        if box:
            pts = [tuple(p) for p in box]
            d.polygon(pts, outline=colour, width=max(3, w // 400))
            x0, y0 = min(p[0] for p in pts), min(p[1] for p in pts)
            tw = d.textlength(label, font=small)
            d.rectangle([x0, y0 - small.size - 6, x0 + tw + 8, y0 - 1], fill=colour)
            d.text((x0 + 4, y0 - small.size - 4), label, fill="white", font=small)
        d.rectangle([w + 20, y + 3, w + 34, y + 17], fill=colour)
        d.text((w + 42, y), f"{label}  ·  {confidence_text(f)}", fill=(90, 90, 90), font=small)
        y += small.size + 4
        d.text((w + 42, y), f["value"], fill=(20, 20, 20), font=font)
        y += font.size + 14
    return canvas
