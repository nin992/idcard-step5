"""Country detection (AUTO mode)."""
import pytest

from id_pipeline.viz import BadInput, check_country, detect_country


def test_country_from_names_mrz_and_labels():
    assert detect_country(["DOCUMENTO NACIONALDEIDENTIDAD", "ESPANA"])[0] == "ESP"
    c, evidence = detect_country(["REPUBLIC OF SERBIA", "P<SRBVUKOVIĆ<<VELIMIR<<<<<<<<<<<<<<<<<<<<<"])
    assert c == "SRB" and "MRZ code SRB" in evidence
    assert detect_country(["ΕΛΛΗΝΙΚΗ ΔΗΜΟΚΡΑΤΙΑ"])[0] == "GRC"
    assert detect_country(["ФАМИЛИЯ", "БОРИСОВ", "ОТЧЕСТВО"])[0] == "RUS"        # Russian field labels
    assert detect_country(["NAME", "12 03 1990"]) == (None, [])
    assert detect_country(["REPUBLIC OF LATVIA", "SUOMI FINLAND"])[0] is None    # a tie: unsure
    assert detect_country(["PPAZEIBRAHIMOV<<NƏRMIN<<<<<<<<<<<<<<<<<<<<<<"])[0] is None   # out of scope


def test_short_label_is_not_an_mrz():
    # Spanish cards print "IDESP" above the support number; only a real 30+ character MRZ line counts
    assert detect_country(["IDESP", "BOJ410106", "ESPANA"]) == ("ESP", ["'ESPANA' -> ESP"])
    assert detect_country(["IDESP"])[0] is None
    assert detect_country(["IDESPBOJ410106<<<<<<<<<<<<<<<<<"])[0] == "ESP"


def test_bad_country():
    assert check_country(" esp ") == "ESP"
    for bad in ("XYZ", "AZE"):
        with pytest.raises(BadInput):
            check_country(bad)
