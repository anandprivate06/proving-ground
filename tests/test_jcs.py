import json
import math

import pytest

from provingground.jcs import canonicalize, format_number


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (0.0, "0"),
        (-0.0, "0"),
        (1.0, "1"),
        (-1.5, "-1.5"),
        (1e21, "1e+21"),
        (1e20, "100000000000000000000"),
        (1e-7, "1e-7"),
        (1.5e-7, "1.5e-7"),
        (0.000001, "0.000001"),
        (123.456, "123.456"),
        (0.1, "0.1"),
        (1e16, "10000000000000000"),
        (4.5e-308, "4.5e-308"),
        (1.7976931348623157e308, "1.7976931348623157e+308"),
        (5e-324, "5e-324"),
        (333333333.3333333, "333333333.3333333"),
        (2**53, "9007199254740992"),
        (2**60, "1152921504606847000"),
        (-42, "-42"),
    ],
)
def test_numbers_follow_ecmascript(value: float, expected: str) -> None:
    assert format_number(value) == expected


def test_rfc8785_sample() -> None:
    # Example from RFC 8785 section 3.2.2 (numbers rewritten as Python values).
    doc = {
        "numbers": [333333333.33333329, 1e30, 4.50, 2e-3, 0.000000000000000000000000001],
        "string": '€$\u000f\nA\'B"\\\\"/',
        "literals": [None, True, False],
    }
    expected = (
        '{"literals":[null,true,false],"numbers":[333333333.3333333,1e+30,4.5,0.002,1e-27],'
        '"string":"€$\\u000f\\nA\'B\\"\\\\\\\\\\"/"}'
    )
    assert canonicalize(doc).decode() == expected


def test_key_order_is_utf16() -> None:
    # RFC 8785 3.2.3 sorting example
    doc = {
        "€": "Euro Sign",
        "\r": "Carriage Return",
        "דּ": "Hebrew Letter Dalet With Dagesh",
        "1": "One",
        "\U0001f600": "Emoji: Grinning Face",
        "\u0080": "Control",
        "ö": "Latin Small Letter O With Diaeresis",
    }
    keys = list(json.loads(canonicalize(doc)))
    assert keys == ["\r", "1", "\u0080", "ö", "€", "\U0001f600", "דּ"]


def test_rejects_non_json() -> None:
    with pytest.raises(ValueError):
        canonicalize(math.nan)
    with pytest.raises(TypeError):
        canonicalize({1: 2})
    with pytest.raises(TypeError):
        canonicalize(object())


def test_roundtrip_and_tuples() -> None:
    assert canonicalize((1, "a", [])) == b'[1,"a",[]]'
    assert json.loads(canonicalize({"b": 1, "a": {"d": None, "c": 2.5}})) == {
        "a": {"c": 2.5, "d": None},
        "b": 1,
    }
