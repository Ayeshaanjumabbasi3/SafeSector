import pandas as pd
import pytest

from src.validation import validate_cell, validate_radius, validate_steps, validate_units, validate_week


@pytest.mark.parametrize("value,expected", [("10", 10), (1, 1), (20, 20), ("7.0", 7)])
def test_valid_units(value, expected):
    assert validate_units(value) == expected


@pytest.mark.parametrize("value", [0, 21, -1, 500, "abc", "", "  ", None, 2.5, True, "NaN", "inf"])
def test_invalid_units(value):
    with pytest.raises(ValueError):
        validate_units(value)


@pytest.mark.parametrize("validator,upper", [(validate_radius, 3), (validate_steps, 20)])
def test_integer_limits(validator, upper):
    assert validator("1") == 1
    assert validator(str(upper)) == upper
    for value in (0, upper + 1, "x", None):
        with pytest.raises(ValueError):
            validator(value)


def test_week_selector():
    weeks = pd.date_range("2025-10-27", periods=5, freq="W-MON")
    assert validate_week("2025-11-10", weeks) == weeks[2]
    for value in ("2025-10-25", "2025-10-28", "2020-01-06", "bad date", None, ""):
        with pytest.raises(ValueError):
            validate_week(value, weeks)


def test_cell_selector():
    assert validate_cell("cell-a", ["cell-a"]) == "cell-a"
    for value in (None, "", "cell-b"):
        with pytest.raises(ValueError):
            validate_cell(value, ["cell-a"])
