"""Showing a result: names and confidence."""
from idcard import field_name, simple_fields


def test_only_what_is_on_the_card():
    answer = {"country": "ESP", "fields": {
        "surname": {"value": "GARCIA", "confidence": 0.994, "iso": None},
        "card_num": {"value": "12345678Z", "confidence": 0.9, "check": {"valid": True}},
        "issue_date": {"value": "22 04 23", "confidence": None, "iso": "2023-04-22"}}}
    assert simple_fields(answer) == [{"field": "Surname", "value": "GARCIA", "confidence": "99%"},
                                     {"field": "DNI number", "value": "12345678Z", "confidence": "90%"},
                                     {"field": "Date of issue", "value": "22 04 23", "confidence": "rescued"}]
    assert field_name("card_num", "SRB") == "Document number" and field_name("new_field") == "New field"
