import pytest

from src.audio.labels import get_category, get_cc_text


@pytest.mark.parametrize("label,expected_category", [
    ("Gunshot, gunfire", "high_impact"),
    ("Explosion", "high_impact"),
    ("Fireworks", "high_impact"),
    ("Laughter", "social"),
    ("Applause", "social"),
    ("Doorbell", "interactive"),
    ("Dog", "interactive"),
    ("Music", "ambient"),
    ("Rain", "ambient"),
    ("Tabla", "ambient"),
    ("completely_unknown_sound", "ambient"),
])
def test_get_category(label, expected_category):
    assert get_category(label) == expected_category


@pytest.mark.parametrize("label,expected_text", [
    ("Gunshot, gunfire", "[gunshot]"),
    ("Explosion", "[explosion]"),
    ("Fireworks", "[firecrackers]"),
    ("Laughter", "[laughter]"),
    ("Applause", "[applause]"),
    ("Crying, sobbing", "[crying]"),
    ("Tabla", "[tabla]"),
    ("Dhol", "[dhol]"),
])
def test_get_cc_text_known(label, expected_text):
    assert get_cc_text(label) == expected_text


def test_get_cc_text_unknown_label():
    text = get_cc_text("Some Unknown Sound, variation")
    assert text.startswith("[") and text.endswith("]")
