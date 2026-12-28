"""Fuzzy partitions: the terms of a quantity, such as Low, Medium and High, and their membership functions."""

import os
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class Partition:
    """n + 1 ordered terms and n boundaries. Around boundary k the membership passes linearly from one term to the next
    over ``bounds[k] - widths[k]`` to ``bounds[k] + widths[k]``; the degrees of a value always sum to 1.

    Values at or below ``above`` count as absent (such as a quantity of 0), and so do missing values.
    """

    terms: tuple[str, ...]
    bounds: tuple[float, ...]
    widths: tuple[float, ...]
    above: float | None = None

    def __post_init__(self):
        for name in ("terms", "bounds", "widths"):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        n = len(self.bounds)
        if n < 1 or len(self.terms) != n + 1 or len(self.widths) != n:
            raise ValueError("n boundaries need n + 1 terms and n widths, with n >= 1")
        if len(set(self.terms)) != n + 1 or not all(t and not set(t) & set(".:\t\n)") for t in self.terms):
            raise ValueError("the terms must be distinct, not empty, and without full stop, colon, tab or ')'")
        if not np.isfinite([*self.bounds, *self.widths]).all() or min(self.widths) < 0:
            raise ValueError("the boundaries must be finite, and the widths finite and not negative")
        for k in range(n - 1):
            left, right = self.bounds[k] + self.widths[k], self.bounds[k + 1] - self.widths[k + 1]
            if left > right and not np.isclose(left, right) or self.bounds[k] >= self.bounds[k + 1]:
                raise ValueError(f"the transitions around {self.bounds[k]} and {self.bounds[k + 1]} overlap")

    @classmethod
    def fromRegionFile(cls, path: str | os.PathLike, sep: str = "\t") -> "Partition":
        """PAMI's region file. Every line is ``lower upper lowerTerm upperTerm``: first a region of the lowest term
        only, then the transitions, and last a region of the highest term only."""
        with open(path, encoding="utf-8") as lines:
            regions = [[x.strip() for x in line.split(sep)] for line in lines if line.strip()]
        if len(regions) < 3 or any(len(r) != 4 for r in regions):
            raise ValueError("a region file needs at least three lines of four fields")
        middle = regions[1:-1]
        terms = [middle[0][2], *(r[3] for r in middle)]
        if [r[2] for r in middle] != terms[:-1] or regions[0][3] != terms[0] or regions[-1][3] != terms[-1]:
            raise ValueError("every region must start with the term with which the previous one ends")
        spans = [(float(r[0]), float(r[1])) for r in middle]
        return cls(terms, [(a + b) / 2 for a, b in spans], [(b - a) / 2 for a, b in spans], float(regions[0][0]))

    @classmethod
    def fromQuantiles(cls, values, terms=("Low", "Medium", "High"), softness: float = 0.25) -> "Partition":
        """Equally filled terms. ``softness`` is the half-width of a transition as a share of the nearest distance
        between two boundaries."""
        if not 0 <= softness <= 0.5:
            raise ValueError("softness must be in [0, 0.5]")
        known = np.asarray(values, float)
        known = known[np.isfinite(known)]
        if not len(known):
            raise ValueError("no values")
        bounds = np.quantile(known, np.arange(1, len(terms)) / len(terms)).tolist()
        gaps = np.diff(bounds)
        near = [min(gaps[max(k - 1, 0):k + 1]) if len(gaps) else np.ptp(known) / 2 for k in range(len(bounds))]
        return cls(terms, bounds, [float(softness * g) for g in near])

    def degrees(self, values) -> np.ndarray:
        """An array with one row per value and one column per term."""
        v = np.asarray(values, float)[..., None]
        bounds, widths = np.array(self.bounds, float), np.array(self.widths, float)
        with np.errstate(divide="ignore", invalid="ignore"):
            rise = np.clip((v - (bounds - widths)) / (2 * widths), 0, 1)
        rise = np.where(widths == 0, v >= bounds, rise)
        ones = np.ones(v.shape)
        found = np.concatenate([ones, rise], -1) - np.concatenate([rise, 0 * ones], -1)
        absent = ~np.isfinite(v) if self.above is None else ~(np.isfinite(v) & (v > self.above))
        return np.where(absent, 0.0, found)


# the membership functions built into PAMI's FCPGrowth: full membership at 1, 6 and 11
CLASSIC = Partition(("L", "M", "H"), (3.5, 8.5), (2.5, 2.5), above=0)
