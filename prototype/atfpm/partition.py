"""Fuzzy partitions whose boundaries are known only up to a tolerance.

A partition has ordered terms t_0 < ... < t_n and boundaries b_1 < ... < b_n. Around b_k the membership passes
linearly from t_(k-1) to t_k over [b_k - w_k, b_k + w_k]. Every boundary may shift independently within
[b_k - e_k, b_k + e_k]; the partitions obtained this way are the *admissible* ones.
"""

from dataclasses import dataclass

import numpy as np


def _rise(values, bound, width):
    if width == 0:
        return (values >= bound).astype(float)
    return np.clip((values - (bound - width)) / (2 * width), 0.0, 1.0)


@dataclass(frozen=True)
class Partition:
    """terms: n+1 names; bounds, widths (half-widths) and tolerances: n numbers each."""

    terms: tuple
    bounds: tuple
    widths: tuple
    tolerances: tuple
    unit: str = ""
    source: str = "user"

    def __post_init__(self):
        for name in ("terms", "bounds", "widths", "tolerances"):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        n = len(self.bounds)
        if n < 1 or len(self.terms) != n + 1 or len(self.widths) != n or len(self.tolerances) != n:
            raise ValueError("n boundaries need n + 1 terms, n widths and n tolerances, with n >= 1")
        if len(set(self.terms)) != n + 1 or not all(isinstance(t, str) and t.strip() for t in self.terms):
            raise ValueError("the terms must be distinct, non-empty strings")
        if not np.isfinite([*self.bounds, *self.widths, *self.tolerances]).all():
            raise ValueError("boundaries, widths and tolerances must be finite")
        if min(self.widths) < 0 or min(self.tolerances) < 0:
            raise ValueError("widths and tolerances must not be negative")
        reach = [w + e for w, e in zip(self.widths, self.tolerances)]
        for k in range(n - 1):
            # Otherwise two transitions could overlap, and a membership could become negative.
            if self.bounds[k] + reach[k] > self.bounds[k + 1] - reach[k + 1]:
                raise ValueError(f"the transitions at {self.bounds[k]} and {self.bounds[k + 1]} can overlap; "
                                 "reduce their widths or tolerances")

    @classmethod
    def around(cls, terms, bounds, softness=0.25, tolerance=0.1, **more):
        """Widths and tolerances as shares of the distance to the nearest other boundary."""
        bounds = [float(b) for b in bounds]
        if softness < 0 or tolerance < 0 or softness + tolerance > 0.5:
            raise ValueError("softness and tolerance must be >= 0 and sum to at most 0.5")
        gaps = np.diff(bounds)
        if len(bounds) == 1:
            near = [abs(bounds[0]) or 1.0]
        else:
            near = [min(gaps[max(k - 1, 0):k + 1]) for k in range(len(bounds))]
        return cls(terms, bounds, [softness * g for g in near], [tolerance * g for g in near], **more)

    def shifted(self, shifts):
        """The admissible partition with the boundaries b_k + shifts[k] and no remaining tolerance."""
        if len(shifts) != len(self.bounds) or any(abs(s) > e for s, e in zip(shifts, self.tolerances)):
            raise ValueError("a shift exceeds its tolerance")
        return Partition(self.terms, [b + s for b, s in zip(self.bounds, shifts)], self.widths,
                         [0.0] * len(self.bounds), self.unit, self.source)

    def degrees(self, values, term):
        """The lowest, nominal and highest degree of ``term`` over all admissible partitions (0 where missing)."""
        k = self.terms.index(term)
        values = np.asarray(values, float)
        known = np.isfinite(values)
        v = np.where(known, values, 0.0)
        result = []
        for sign in (1, 0, -1):             # a higher lower boundary and a lower upper boundary shrink the term
            left = right = None
            if k > 0:
                left = _rise(v, self.bounds[k - 1] + sign * self.tolerances[k - 1], self.widths[k - 1])
            if k < len(self.bounds):
                right = _rise(v, self.bounds[k] - sign * self.tolerances[k], self.widths[k])
            degree = (1.0 if left is None else left) - (0.0 if right is None else right)
            result.append(np.where(known, np.clip(degree, 0.0, 1.0), 0.0))
        return tuple(result)

    def witness(self, terms, lowest=True):
        """Shifts that bring all ``terms`` to their lowest (or highest) degree at once, or None on a conflict."""
        shifts = [0.0] * len(self.bounds)
        wanted = {}
        for term in terms:
            k = self.terms.index(term)
            for j, sign in ((k - 1, 1), (k, -1)):
                if 0 <= j < len(self.bounds):
                    sign = sign if lowest else -sign
                    if wanted.setdefault(j, sign) != sign and self.tolerances[j] > 0:
                        return None
                    shifts[j] = sign * self.tolerances[j]
        return shifts
