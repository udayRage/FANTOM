"""Robust fuzzy frequent patterns: one depth-first search with a lower and an upper bound of the fuzzy support.

The degree of a pattern in a row is the minimum degree of its fuzzy items, and its fuzzy support is the sum over the
rows. With the lowest and the highest degrees over the admissible partitions, this gives low <= support <= high for
every admissible partition. Both bounds are anti-monotone, as adding an item never raises a minimum. Hence:

- a *certain* pattern has low >= minSup: it is frequent under every admissible partition;
- a *possible* pattern has low < minSup <= high; every pattern below ``high`` is pruned with its supersets.

The bounds are attained (``exact``) if one shift of every partition serves all fuzzy items of the pattern. The only
conflict arises when items that share a partition take adjacent terms, which pull their common boundary in opposite
directions; then low and high are valid but may not be attained.
"""

from dataclasses import dataclass

import numpy as np

EPSILON = 1e-9                                       # relative tolerance for the rounding of sums of degrees


@dataclass(frozen=True)
class Pattern:
    items: tuple                                     # ((attribute, term), ...), sorted
    low: float
    support: float                                   # under the nominal partition
    high: float
    certain: bool
    nominal: bool                                    # frequent under the nominal partition
    exact: bool                                      # low and high are attained by admissible partitions


def threshold(minSup, rows):
    """An int is a sum of degrees; a float in (0, 1] is a proportion of the rows."""
    if isinstance(minSup, bool) or not isinstance(minSup, (int, float, np.integer, np.floating)):
        raise ValueError("minSup must be a number")
    if isinstance(minSup, (int, np.integer)):
        if minSup < 1:
            raise ValueError("an int minSup must be at least 1")
        return float(minSup)
    if not 0 < minSup <= 1:
        raise ValueError("a float minSup must be in (0, 1]")
    return float(minSup) * rows


def witnesses(items, partitions, assignment, lowest=True):
    """{partition name: shifts} attaining the bound of the pattern, or None if its items conflict."""
    terms = {}
    for attribute, term in items:
        terms.setdefault(assignment[attribute], []).append(term)
    found = {name: partitions[name].witness(group, lowest) for name, group in terms.items()}
    return None if any(shifts is None for shifts in found.values()) else found


def mine(columns, partitions, assignment, minSup, maxLength=None, maxPatterns=1_000_000):
    """All certain and possible patterns.

    columns: {attribute: values, NaN where missing}; partitions: {name: Partition};
    assignment: {attribute: partition name}. At most one term of an attribute is in a pattern.
    """
    lengths = {len(values) for values in columns.values()}
    if len(lengths) != 1 or 0 in lengths:
        raise ValueError("the columns must be non-empty and equally long")
    if maxLength is not None and maxLength < 1:
        raise ValueError("maxLength must be at least 1")
    needed = threshold(minSup, lengths.pop())
    least = needed * (1 - EPSILON)
    singles = []
    for attribute, values in columns.items():
        partition = partitions[assignment[attribute]]
        for term in partition.terms:
            low, nominal, high = partition.degrees(values, term)
            if high.sum() >= least:
                rows = np.flatnonzero(high)
                singles.append(((attribute, term), rows, np.stack([low[rows], nominal[rows], high[rows]])))
    singles.sort(key=lambda node: (node[2][2].sum(), node[0]))
    patterns = []

    def search(prefix, nodes):
        for index, (item, rows, degrees) in enumerate(nodes):
            items = tuple(sorted(prefix + (item,)))
            low, support, high = (float(x) for x in degrees.sum(axis=1))
            exact = all(witnesses(items, partitions, assignment, side) is not None for side in (True, False))
            patterns.append(Pattern(items, low, support, high, low >= least, support >= least, exact))
            if len(patterns) > maxPatterns:
                raise RuntimeError(f"more than {maxPatterns} patterns; raise minSup or set maxLength")
            if maxLength is not None and len(items) >= maxLength:
                continue
            children = []
            for other, otherRows, otherDegrees in nodes[index + 1:]:
                if other[0] == item[0]:
                    continue
                common, left, right = np.intersect1d(rows, otherRows, assume_unique=True, return_indices=True)
                if len(common) < least:              # a degree is at most 1
                    continue
                joined = np.minimum(degrees[:, left], otherDegrees[:, right])
                if joined[2].sum() >= least:
                    children.append((other, common, joined))
            search(prefix + (item,), children)

    search((), singles)
    return sorted(patterns, key=lambda p: (-p.low, len(p.items), p.items))
