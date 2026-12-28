"""Random fuzzy databases for tests and experiments."""

import numpy as np

from fathom.data.database import FuzzyDatabase
from fathom.fuzzify import Partition, fuzzifyTable


def randomDatabase(rows: int, items: int, density: float = 0.5, temporal: bool = False,
                   terms: tuple[str, ...] = ("Low", "Medium", "High"), decimals: int = 2, seed=None) -> FuzzyDatabase:
    """Independent quantities, uniform in [0, 1), each present with the probability ``density``."""
    if rows < 1 or items < 1 or not 0 < density <= 1 or len(terms) < 2:
        raise ValueError("rows and items must be at least 1, density in (0, 1], and there must be two terms or more")
    rng = np.random.default_rng(seed)
    values = np.where(rng.random((items, rows)) < density, rng.random((items, rows)).round(decimals), np.nan)
    step = 1 / len(terms)
    partition = Partition(terms, [step * k for k in range(1, len(terms))], [step / 2] * (len(terms) - 1))
    stamps = np.cumsum(rng.integers(1, 4, rows)) if temporal else None
    return fuzzifyTable({f"i{k}": column for k, column in enumerate(values)}, partition, stamps)


def familyDatabase(family: str, rows: int, items: int, seed: int) -> FuzzyDatabase:
    """A database of one of several families that differ in what makes mining hard.

    independent : no structure; groups : items that follow common hidden factors, as nearby sensors do;
    skewed : a few common items and many rare ones, as in retail; seasonal : quantities with a daily cycle;
    bursts : items that occur in short episodes; dense : every item in every row, with overlapping terms.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(rows)
    if family == "independent":
        values, present = rng.random((items, rows)), rng.uniform(0.2, 0.6)
    elif family == "groups":
        factors = rng.random((max(2, items // 8), rows))
        values = 0.75 * factors[rng.integers(len(factors), size=items)] + 0.25 * rng.random((items, rows))
        present = rng.uniform(0.3, 0.9)
    elif family == "skewed":
        values = rng.beta(1, 3, (items, rows))
        present = np.clip(0.8 / np.arange(1, items + 1)[:, None] ** rng.uniform(0.4, 0.9), 0.002, 1)
    elif family == "seasonal":
        phase = rng.random((items, 1)) * 0.3
        values = 0.5 + 0.35 * np.sin(2 * np.pi * (t / 24 + phase)) + 0.1 * rng.standard_normal((items, rows))
        present = rng.uniform(0.5, 0.9)
    elif family == "bursts":
        values = rng.random((items, rows))
        present = 0.02 + 0.7 * (rng.random((items, rows // 50 + 1)) < 0.25).repeat(50, axis=1)[:, :rows]
    elif family == "dense":
        values, present = np.clip(0.5 + 0.2 * rng.standard_normal((items, rows)), 0, 1), 1.0
    else:
        raise ValueError(f"unknown family {family!r}")
    values = np.where(rng.random((items, rows)) < present, np.clip(values, 0, 1).round(3), np.nan)
    partition = Partition(("Low", "Medium", "High"), (0.35, 0.65), (0.12, 0.12))
    return fuzzifyTable({f"i{k}": column for k, column in enumerate(values)}, partition, t + 1)


FAMILIES = ("independent", "groups", "skewed", "seasonal", "bursts", "dense")
