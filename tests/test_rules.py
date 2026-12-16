"""Correction rules, plain Latin and reading order."""
from id_pipeline.viz import fix_mixed_script, fix_spanish_numbers, postprocess_lines, reading_order, to_latin
from conftest import box


def test_mixed_alphabet_words():
    cases = [  # (as read, after the rule, why)
        ("AHTOHOBИЧ", "АНТОНОВИЧ", "И, Ч exist only in Cyrillic"),
        ("TYЛA", "ТУЛА", "Л exists only in Cyrillic"),
        ("ΚΟMΟTHΝΗ", "ΚΟΜΟΤΗΝΗ", "no unique letter: Greek majority"),
        ("01NΟV30", "01NOV30", "V exists only in Latin"),
        ("Apχή", "Αρχή", "χ, ή exist only in Greek"),
        ("CAMAPA", "CAMAPA", "one alphabet only: unsafe to change"),
        ("KΟMΟTΙNΙ", "KΟMΟTΙNΙ", "4 against 4: a tie, left alone"),
        ("Δaтa", "Δaтa", "unique letters from two alphabets: a real misread"),
        ("ΑΘΗΝΑ ATHINA", "ΑΘΗΝΑ ATHINA", "each word in one alphabet"),
    ]
    for read, expected, why in cases:
        assert fix_mixed_script(read) == expected, why


def test_spanish_numbers_only_on_spanish_cards():
    assert fix_spanish_numbers("512099511") == "51209951I"      # DNI: the last position is a letter
    assert fix_spanish_numbers("A00558044") == "AOO558044"      # support number: 3 letters + 6 digits
    for unchanged in ("51209951Z", "512099513", "17 08 2029", "1234567"):
        assert fix_spanish_numbers(unchanged) == unchanged
    assert postprocess_lines(["512099511"], "ESP") == ["51209951I"]
    assert postprocess_lines(["512099511"], "SRB") == ["512099511"]


def test_plain_latin():
    cases = {"MARKOVIĆ": "MARKOVIC", "MARKOVIČ": "MARKOVIC", "KALNIŅŠ JŪRMALA": "KALNINS JURMALA",
             "NƏRMİN": "NERMIN", "Ä Æ ß Ł Đ ı": "A AE SS L D I", "АНТОНОВИЧ": "ANTONOVICH",
             "Щукин Юрий": "SHCHUKIN IURII", "ΚΟΜΟΤΗΝΗ": "KOMOTINI", "Τύπος": "TYPOS",
             "28.11.2004 / M03269047": "28.11.2004 / M03269047"}
    for text, latin in cases.items():
        assert to_latin(text) == latin, text
    assert to_latin("KΟMΟTΙNΙ") == to_latin("KOMOTINI")         # alphabet mix-ups disappear in plain Latin


def test_reading_order_rows_then_columns():
    found = [{"text": "C", "box": box(10, 60, 50, 80)}, {"text": "B", "box": box(120, 22, 160, 38)},
             {"text": "A", "box": box(10, 20, 90, 40)}]
    assert [l["text"] for l in reading_order(found)] == ["A", "B", "C"]
