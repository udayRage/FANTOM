"""Membership degrees and supports as integers.

A degree is stored in units of 10^-9 (int32) and a support as the int64 sum of such units. Every degree with at most
nine decimals is therefore exact, sums do not depend on the order of the additions or the number of threads, and a
support that equals its threshold is always recognised. A degree with more decimals is rounded to nine.
"""

import math
from decimal import Decimal
from fractions import Fraction
from numbers import Integral, Real

UNIT = 10**9


def degreeToUnits(value) -> int:
    """A degree in [0, 1], given as a number or as text, in units."""
    try:
        units = int((Decimal(str(value).strip()) * UNIT).to_integral_value())
    except ArithmeticError as error:
        raise ValueError(f"{value!r} is not a membership degree") from error
    if not 0 <= units <= UNIT:
        raise ValueError(f"the membership degree {value!r} is outside [0, 1]")
    return units


def _exact(name, value) -> Fraction:
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number, not {value!r}")
    return Fraction(int(value)) if isinstance(value, Integral) else Fraction(str(value))


def amount(name: str, value, total: int, scale: int = 1) -> int:
    """The smallest integer (times ``scale``) that satisfies a minimum threshold.

    An int is an absolute amount of at least 1; a float in (0, 1] is a proportion of ``total``.
    """
    exact = _exact(name, value)
    if isinstance(value, Integral):
        if exact < 1:
            raise ValueError(f"{name}={value}: an int is an absolute amount and must be at least 1")
        return int(exact) * scale
    if not 0 < exact <= 1:
        raise ValueError(f"{name}={value}: a float is a proportion and must be in (0, 1]")
    return max(1, math.ceil(exact * total * scale))


def ratio(name: str, value) -> Fraction:
    """A number in (0, 1] as an exact fraction."""
    exact = _exact(name, value)
    if not 0 < exact <= 1:
        raise ValueError(f"{name}={value} must be in (0, 1]")
    return exact


def duration(name: str, value) -> int:
    """A duration in the unit of the timestamps, checked."""
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name}={value!r} must be an int of at least 1, in the unit of the timestamps")
    return int(value)
