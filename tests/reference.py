"""The definitions of the patterns, evaluated by enumeration with exact fractions. Shares no code with fathom."""

import itertools
from fractions import Fraction


SCALE = 1000                                         # integers in thousandths are exact for up to three decimals


def scaled(rows):
    found = [{label: degree * SCALE for label, degree in row.items()} for row in rows]
    assert all(degree.denominator == 1 for row in found for degree in row.values())
    return [{label: int(degree) for label, degree in row.items()} for row in found]


def read(text):
    """rows of {label: degree}, and timestamps or None; ``text`` as in a transactional or temporal file."""
    rows, stamps = [], []
    for line in text.splitlines():
        left, right = line.rsplit(":", 1)
        names, values = left.split("\t"), [Fraction(x) for x in right.split("\t") if x]
        if len(names) == len(values) + 1:
            stamps.append(int(names.pop(0)))
        rows.append(dict(zip(names, values)))
    return rows, stamps or None


def item(label):
    return label.rsplit(".", 1)[0]


def itemsets(rows, stamps, minSup, minAllConf=None, maxPer=None, maxIAT=None, minPS=None, near=None, maxLength=None):
    rows = scaled(rows)
    labels = sorted({label for row in rows for label in row})
    found = {}
    count = {label: sum(row.get(label, 0) > 0 for row in rows) for label in labels}
    for size in range(1, (maxLength or len({item(x) for x in labels})) + 1):
        for pattern in itertools.combinations(labels, size):
            items = [item(x) for x in pattern]
            if len(set(items)) < size:
                continue
            if near is not None and any(b not in near.get(a, ()) for a, b in itertools.permutations(items, 2)):
                continue
            degrees = [min([row.get(x, 0) for x in pattern]) for row in rows]
            support = Fraction(sum(degrees), SCALE)
            if support == 0 or support < minSup:
                continue
            measures = {"support": support}
            if minAllConf is not None:
                measures["allConf"] = support / max(count[x] for x in pattern)
                if measures["allConf"] < minAllConf:
                    continue
            if maxPer is not None or maxIAT is not None:
                at = [t for t, degree in zip(stamps, degrees) if degree > 0]
                if maxPer is not None:
                    measures["periodicity"] = max(b - a for a, b in itertools.pairwise([0, *at, max(stamps)]))
                    if measures["periodicity"] > maxPer:
                        continue
                if maxIAT is not None:
                    measures["periodicSupport"] = sum(b - a <= maxIAT for a, b in itertools.pairwise(at))
                    if measures["periodicSupport"] < minPS:
                        continue
            found[pattern] = measures
    return found


def coverage(rows, minRF, minCS, maxOR):
    """Labels with equal totals are ordered by their first occurrence in the file."""
    rows, totals = scaled(rows), {}
    for row in rows:
        for label, degree in row.items():
            totals[label] = totals.get(label, 0) + degree
    order = sorted((x for x in totals if totals[x] >= minRF * len(rows) * SCALE), key=lambda x: -totals[x])
    found = {}
    for size in range(1, len(order) + 1):
        for pattern in itertools.combinations(order, size):
            union, ok = [0] * len(rows), True
            for label in pattern:
                column = [row.get(label, 0) for row in rows]
                ok = ok and sum(map(min, union, column)) <= maxOR * totals[label]
                union = list(map(max, union, column))
            if ok and sum(union) >= minCS * len(rows) * SCALE:
                found[tuple(sorted(pattern))] = {"coverage": Fraction(sum(union), SCALE)}
    return found
