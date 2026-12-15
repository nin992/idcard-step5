"""KIE (key information extraction): turns the OCR lines into named fields, using the
per-country templates (position, format, length of each field) in kie_templates.json,
measured beforehand from labelled IDNet cards (the research tools' kie-learn)."""

import json
import re
from pathlib import Path

from .normalize import DATE_FIELDS, parse_date


# Turns the lines into named fields. IDNet cards use one fixed layout per country, so
# each field is looked for where it sat on the learning cards (evaluate.py kie-learn
# saves those positions in results/kie_templates.json). A line is a candidate for a
# field when it is near that position; a line whose format matches the field's learned
# format (e.g. 99.99.9999) is preferred. Each line is used for at most one field.
# Spanish issue date: hidden under the initials, so it comes from the rescue (step 6).
KIE_MAX_DISTANCE = 0.06      # fraction of the card size: further away = not this field
KIE_FORMAT_PENALTY = 0.03    # added to the distance when the format does not match


def value_shape(value: str) -> str:
    """The format of a value without its content: digits -> 9, a run of letters -> A.
    '22 04 23' -> '99 99 99', '22409292R' -> '99999999A', 'MARTÍN' -> 'A'."""
    out = []
    for c in value.strip():
        if c.isdigit():
            out.append("9")
        elif c.isalpha():
            if not out or out[-1] != "A":
                out.append("A")
        else:
            out.append(c)
    return "".join(out)


def geometry(box, width: int, height: int) -> dict:
    """Centre and height of a box as fractions of the image size (0..1)."""
    xs, ys = [p[0] for p in box], [p[1] for p in box]
    return {"x": (min(xs) + max(xs)) / 2 / width, "y": (min(ys) + max(ys)) / 2 / height,
            "h": (max(ys) - min(ys)) / height}


# The templates: idcard/kie_templates.json if it is there (copy it in once, so this folder
# works on its own), else extract_txt/results/kie_templates.json (where kie-learn saves it).
_HERE = Path(__file__).resolve().parent
KIE_TEMPLATES_PATH = next((p for p in (_HERE / "kie_templates.json",
                                       _HERE.parents[1] / "results" / "kie_templates.json") if p.exists()),
                          _HERE / "kie_templates.json")


def load_templates(path) -> dict:
    """{country: {field: template}} from kie_templates.json, or {} if the file is missing."""

    path = Path(path)
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))["templates"]


def cut_value(text: str, t: dict) -> str:
    """The value part of a line that also holds the field's label: the last (or first)
    t['words'] words when kie-learn saw the value there ('Kön (3) F' -> 'F')."""
    part, n = t.get("part"), t.get("words")
    words = text.split()
    if not n or len(words) <= n or part not in ("end", "start"):
        return text
    return " ".join(words[-n:] if part == "end" else words[:n])


def _plausible(value: str, t: dict) -> bool:
    """Length within reach of the learned lengths (OCR may add or drop a little), and
    a field whose values are all letters (names, sex) needs at least one letter."""
    n = len(value.replace(" ", ""))
    if "length" in t:
        lo, hi = t["length"]
        if n > max(2 * hi, hi + 3):
            return False
    formats = t.get("formats", {})
    if formats and all("9" not in f for f in formats) and not any(c.isalpha() for c in value):
        return False
    return True


def _needs_format(t: dict) -> bool:
    """Dates and numbers (every learned format contains digits) must look like one."""
    formats = t.get("formats", {})
    return bool(formats) and all("9" in f for f in formats)


def _compatible(text: str, field: str, t: dict) -> bool:
    """Close enough to the learned format: the same once spaces and punctuation are
    ignored (29 111991 for 99 99 9999), or for a date field, any real date."""
    bare = lambda f: re.sub(r"[^A9]", "", f)
    if bare(value_shape(text)) in {bare(f) for f in t.get("formats", {})}:
        return True
    return field in DATE_FIELDS and parse_date(text, DATE_FIELDS[field]) is not None


KIE_MIN_SHARE = 0.5   # fewer of the country's fields found than this = not the learned layout


def layout_matches(fields: dict, country: str, templates: dict) -> tuple[bool, int, int]:
    """(enough of the country's positioned fields were found?, found, expected)."""
    positioned = [f for f, t in templates.get(country, {}).items() if t.get("matched")]
    found = sum(f in fields for f in positioned)
    return (not positioned or found >= KIE_MIN_SHARE * len(positioned)), found, len(positioned)


def _score(line: dict):
    """The OCR's confidence for a line (0..1), or None (e.g. a rescued line)."""
    return round(line["score"], 3) if line.get("score") is not None else None


def extract_fields(lines: list[dict], size: tuple[int, int], country: str, templates: dict) -> dict:
    """lines: [{text, box (None for a rescued line), source?}] after the rules (and rescue);
    size: (width, height) of the image. Returns {field: {value, line, distance, format_ok}}."""
    fields = templates.get(country, {})
    w, h = size
    pairs = []
    for field, t in fields.items():
        if not t.get("matched"):
            continue
        for i, l in enumerate(lines):
            if not l.get("box"):
                continue
            g = geometry(l["box"], w, h)
            d = ((g["x"] - t["x"]) ** 2 + (g["y"] - t["y"]) ** 2) ** 0.5
            if d > KIE_MAX_DISTANCE:
                continue
            value = cut_value(l["text"], t)
            if not _plausible(value, t):
                continue                              # far too long (a label next to 'F'), or no letters for a name
            ok = value_shape(value) in t.get("formats", {})
            if not ok and _needs_format(t) and not _compatible(value, field, t):
                continue                              # a date/number field never takes text such as a signature
            pairs.append((d + (0 if ok else KIE_FORMAT_PENALTY), field, i, d, ok))
    out, used = {}, set()
    for cost, field, i, d, ok in sorted(pairs):        # closest pairs first, each line once
        if field in out or i in used:
            continue
        out[field] = {"value": cut_value(lines[i]["text"], fields[field]), "confidence": _score(lines[i]),
                      "line": i + 1, "distance": round(d, 4), "format_ok": ok}
        used.add(i)
    # fields that have no learned position: the Spanish issue date comes from the rescue
    for field, t in fields.items():
        if field in out or t.get("matched"):
            continue
        rescued = [i for i, l in enumerate(lines) if not l.get("box") and "rescue" in l.get("source", "")]
        if country == "ESP" and field == "issue_date" and rescued:
            i = rescued[0]
            out[field] = {"value": lines[i]["text"], "confidence": None, "line": i + 1, "distance": None,
                          "format_ok": value_shape(lines[i]["text"]) in t.get("formats", {})}
    return dict(sorted(out.items(), key=lambda kv: kv[1]["line"]))     # in reading order
