"""Validate user input for forecasts and patrol planning."""

from decimal import Decimal, InvalidOperation
from datetime import date, datetime

import numpy as np
import pandas as pd


MAX_UNITS = 20
MAX_RADIUS = 3
MAX_STEPS = 20


def whole_number(value, name, maximum, unit=""):
    if isinstance(value, (bool, np.bool_)) or value is None or not str(value).strip():
        raise ValueError(f"Enter a whole number for {name.lower()}.")
    try:
        number = Decimal(str(value).strip())
    except InvalidOperation as exc:
        raise ValueError(f"{name} must be a number.") from exc
    if not number.is_finite() or number != number.to_integral_value():
        raise ValueError(f"{name} must be a finite whole number.")
    if not 1 <= number <= maximum:
        raise ValueError(f"{name} must be between 1 and {maximum}{unit}.")
    return int(number)


def validate_units(value):
    return whole_number(value, "Patrol units", MAX_UNITS)


def validate_radius(value):
    return whole_number(value, "Coverage radius", MAX_RADIUS, " hops")


def validate_steps(value):
    return whole_number(value, "Simulation steps", MAX_STEPS)


def validate_week(week, available):
    if not isinstance(week, (str, date, datetime, pd.Timestamp, np.datetime64)) or (
        isinstance(week, str) and not week.strip()
    ):
        raise ValueError("Choose a forecast week.")
    try:
        selected = pd.Timestamp(week)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Choose a valid forecast date.") from exc
    allowed = pd.DatetimeIndex(available)
    if pd.isna(selected) or selected not in allowed:
        raise ValueError("Choose an available Monday from the forecast data.")
    return selected


def validate_cell(cell, available):
    if not isinstance(cell, str) or not cell.strip():
        raise ValueError("Select a cell.")
    if cell not in set(available):
        raise ValueError("Choose a cell from the selected community area.")
    return cell
