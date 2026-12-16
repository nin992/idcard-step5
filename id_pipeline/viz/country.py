"""Country detection for AUTO mode: MRZ code, country names and field labels; and the
script evidence used when no country is found."""

import re

from .latin import to_latin


# Evidence: an MRZ line (>= 30 characters with '<' fillers) with the issuing country
# code (2 points); country names or Russian field labels, compared in plain Latin
# (1 point each). Most points wins; a tie or nothing -> None. In the full pipeline
# this is step 3 (document identification); this is a simple keyword version.
KEYWORDS = {   # plain-Latin, spaces removed; OCR misreads seen in the tests included
    "ALB": ["SHQIPERI", "ALBANIA"],
    "ESP": ["ESPANA", "DOCUMENTONACIONAL", "SPAIN"],
    "EST": ["EESTI", "ESTONIA"],
    "FIN": ["SUOMI", "FINLAND"],
    "GRC": ["ELLINIKI", "HELLENIC", "GREECE"],
    "LVA": ["LATVIJA", "LATVIA"],
    # Russian also by its field labels: ФАМИЛИЯ, ОТЧЕСТВО, МЕСТО РОЖДЕНИЯ (no other
    # in-scope country prints these; Serbian uses ПРЕЗИМЕ)
    "RUS": ["ROSSIISKAIA", "ROSSIIA", "RUSSIANFEDERATION", "RUSSIA", "FAMILIIA", "OTCHESTVO",
            "MESTOROZHDENIIA"],
    "SRB": ["SRBIJA", "SERBIA", "SERBIE"],
    "SVK": ["SLOVENSKA", "SLOVAK"],
}


MRZ_START = re.compile(r"^[PIACV][A-Z<]([A-Z]{3})")


def detect_country(lines: list[str]) -> tuple[str | None, list[str]]:
    """Return (country code or None, evidence found)."""
    points, evidence = {}, []
    for line in lines:
        compact = line.replace(" ", "").upper()
        # a real MRZ line is long and uses '<' fillers; a short label such as
        # "IDESP" (Spanish support-number label) must not count as one
        if len(compact) < 30 or "<" not in compact:
            continue
        m = MRZ_START.match(compact)
        if m and m.group(1) in KEYWORDS:
            points[m.group(1)] = points.get(m.group(1), 0) + 2
            evidence.append(f"MRZ code {m.group(1)}")
    text = re.sub(r"[^A-Z]", "", to_latin(" ".join(lines)))
    for country, words in KEYWORDS.items():
        for w in words:
            if w in text:
                points[country] = points.get(country, 0) + 1
                evidence.append(f"'{w}' -> {country}")
                break                                 # one keyword point per country
    if not points:
        return None, evidence
    ranked = sorted(points.items(), key=lambda kv: -kv[1])
    if len(ranked) > 1 and ranked[0][1] == ranked[1][1]:
        return None, evidence + ["tie: " + ", ".join(c for c, _ in ranked[:2])]
    return ranked[0][0], evidence


# Letters that exist in only one alphabet (no look-alike twin in the others)
CYRILLIC_ONLY = set("БГДЖЗИЙЛПФЦЧШЩЪЫЬЭЮЯбвгдёжзийклмнптфцчшщъыьэюя")


GREEK_ONLY = set("ΓΔΘΛΞΠΣΦΨΩαβγδεζηθικλμνξπρσςτυφχψωάέήίόύώ")


def script_evidence(lines: list[dict], alphabet: str) -> tuple[float, int]:
    """(mean confidence weighted by text length, count of letters unique to `alphabet`)
    for one model's reading. alphabet: 'cyrillic', 'greek' or 'latin'."""
    total = sum(len(l["text"]) for l in lines)
    conf = sum(l["score"] * len(l["text"]) for l in lines) / total if total else 0.0
    unique = {"cyrillic": CYRILLIC_ONLY, "greek": GREEK_ONLY}.get(alphabet, set())
    return round(conf, 3), sum(c in unique for l in lines for c in l["text"])
