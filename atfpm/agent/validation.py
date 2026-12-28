"""The Validation agent: checks a result without the search engine.

It computes with whole columns in NumPy and shares with the engine only the definitions. For the co-occurrence
families every constraint is anti-monotone: if a pattern satisfies them, so does every part of it. A result is hence
exact, neither wrong nor incomplete, if and only if (1) it contains the prefix of each of its patterns, and (2) for the
empty pattern and each pattern P in it, the labels x after P with which P + x satisfies the constraints are exactly
those with which P + x is in the result. The check of (2) on the whole database is the *certificate*.
"""

import itertools
import json
import math
import time
from fractions import Fraction

import numpy as np

from atfpm.data.database import FuzzyDatabase

UNIT = 10**9


def readPatterns(path) -> dict[tuple[str, ...], dict]:
    """The patterns of a result file; a repeated pattern is an error."""
    found = {}
    with open(path, encoding="utf-8") as lines:
        for line in lines:
            entry = json.loads(line)
            key = tuple(sorted(entry["items"]))
            if key in found:
                raise ValueError(f"the pattern {key} occurs twice")
            found[key] = entry["values"]
    return found


def _least(value, total, scale=1):
    return value * scale if isinstance(value, int) else max(1, math.ceil(Fraction(str(value)) * total * scale))


class _Checker:
    def __init__(self, database: FuzzyDatabase, parameters: dict, neighbours):
        self.database, self.p = database, parameters
        rows, n = len(database), len(database.names)
        self.rowOf = np.repeat(np.arange(rows), np.diff(database.indptr))
        order = np.argsort(database.labels, kind="stable")
        self.at = np.r_[0, np.cumsum(np.bincount(database.labels, minlength=n))]
        self.colRow, self.colDegree = self.rowOf[order], database.degrees[order].astype(np.int64)
        self.count = np.diff(self.at)
        self.least = _least(parameters["minSup"], rows, UNIT)
        self.ps = _least(parameters["minPS"], rows - 1) if parameters.get("minPS") is not None else 0
        self.conf = Fraction(str(parameters["minAllConf"])) if parameters.get("minAllConf") is not None else None
        self.near = None if neighbours is None else neighbours.relation
        self.end = int(database.stamps.max()) if database.stamps is not None and rows else 0
        singles = [self.column(x) for x in range(n)]
        self.support = np.array([int(d.sum()) for _, d in singles], np.int64)
        allowed = set(range(n))
        if parameters.get("termsPerItem"):
            rank = {}
            for x in range(n):
                periodic = self.times(singles[x][0])[1] if parameters.get("maxIAT") else 0
                rank.setdefault(int(database.itemOf[x]), []).append((-int(self.support[x]), -periodic, x))
            allowed = {x for entries in rank.values() for _, _, x in sorted(entries)[:parameters["termsPerItem"]]}
        self.singles = {x: m for x in allowed if (m := self.measures((x,), int(self.support[x]), singles[x][0]))}

    def column(self, x):
        part = slice(self.at[x], self.at[x + 1])
        return self.colRow[part], self.colDegree[part]

    def times(self, rows):
        """(periodicity, periodic support) of the rows in which a pattern occurs."""
        at = np.sort(self.database.stamps[rows]).astype(np.int64)
        whole = np.diff(np.r_[self.database.start, at, self.end])
        limit = self.p.get("maxIAT")
        return int(whole.max()), int((np.diff(at) <= limit).sum()) if limit else 0

    def measures(self, labels, support, rows):
        """The measures of a pattern if it satisfies every constraint, else None."""
        if support < self.least or support == 0:
            return None
        found = {"support": support / UNIT}
        if self.conf is not None:
            largest = max(int(self.count[x]) for x in labels)
            if support * self.conf.denominator < self.conf.numerator * largest * UNIT:
                return None
            found["allConf"] = support / UNIT / largest
        if self.p.get("maxPer") or self.p.get("maxIAT"):
            period, periodic = self.times(rows)
            if self.p.get("maxPer"):
                if period > self.p["maxPer"]:
                    return None
                found["periodicity"] = period
            if self.p.get("maxIAT"):
                if periodic < self.ps:
                    return None
                found["periodicSupport"] = periodic
        return found

    def allowed(self, labels, x):
        items, item = [int(self.database.itemOf[y]) for y in labels], int(self.database.itemOf[x])
        if item in items:
            return False
        names = self.database.itemNames
        return self.near is None or all(names[item] in self.near.get(names[y], ()) for y in items)


def _same(reported, computed):
    return reported.keys() == computed.keys() and all(
        math.isclose(reported[k], computed[k], rel_tol=1e-9, abs_tol=1e-9) for k in computed)


def certify(database: FuzzyDatabase, parameters: dict, patterns: dict, neighbours=None, seconds: float | None = 60,
            memoryMB: float = 512) -> dict:
    """``status`` is ``exact`` (proven), ``refuted`` (with ``problems``) or ``partial`` (``checked`` patterns were
    correct with all their extensions, but a limit left the others unchecked)."""
    deadline = None if seconds is None else time.monotonic() + seconds
    checker = _Checker(database, parameters, neighbours)
    index = {name: x for x, name in enumerate(database.names)}
    result, problems = {}, []
    for labels, values in patterns.items():
        if any(label not in index for label in labels):
            return {"status": "refuted", "checked": 0, "of": len(patterns), "problems": [f"{labels} is unknown"]}
        result[tuple(sorted(index[label] for label in labels))] = values
    name = lambda key: " ".join(database.names[x] for x in key)

    def compare(prefix, expected, reported):
        for x in expected.keys() | reported.keys():
            if x not in reported:
                problems.append(f"{name((*prefix, x))} is missing")
            elif x not in expected:
                problems.append(f"{name((*prefix, x))} does not satisfy the constraints")
            elif not _same(reported[x], expected[x]):
                problems.append(f"{name((*prefix, x))} has the measures {expected[x]}, not {reported[x]}")

    children = {}
    for key, values in result.items():
        if len(key) > 1 and key[:-1] not in result:
            problems.append(f"{name(key[:-1])} is missing, although it is part of {name(key)}")
        children.setdefault(key[:-1], {})[key[-1]] = values
    compare((), checker.singles, children.get((), {}))
    checked, limit = 0, parameters.get("maxLength")
    labels = np.array(sorted(checker.singles), np.int64)
    dense = len(labels) * len(database) * 4 <= memoryMB * 2**20
    if dense and not problems:
        matrix = np.zeros((len(labels), len(database)), np.int32)
        for i, x in enumerate(labels.tolist()):
            rows, degrees = checker.column(x)
            matrix[i, rows] = degrees
        place = {x: i for i, x in enumerate(labels.tolist())}
        for key in result:
            if problems or deadline is not None and time.monotonic() > deadline:
                break
            if limit is None or len(key) < limit:
                degree = matrix[[place[x] for x in key]].min(0)
                rows = np.flatnonzero(degree)
                after = place[key[-1]] + 1
                shared = np.minimum(matrix[after:][:, rows], degree[rows])
                support = shared.sum(1, dtype=np.int64)
                expected = {}
                for i in np.flatnonzero(support >= checker.least).tolist():
                    x = int(labels[after + i])
                    if checker.allowed(key, x) and (m := checker.measures((*key, x), int(support[i]),
                                                                          rows[shared[i] > 0])):
                        expected[x] = m
                compare(key, expected, children.get(key, {}))
            elif key in children:
                problems.append(f"{name(key)} has extensions that are longer than maxLength")
            checked += 1
    status = "refuted" if problems else "exact" if dense and checked == len(result) else "partial"
    return {"status": status, "checked": checked, "of": len(result), "problems": problems[:5]}


def recompute(database: FuzzyDatabase, parameters: dict, patterns: dict, limit: int = 200) -> list[str]:
    """Recompute the support of up to ``limit`` patterns, spread over the result; for databases too large to certify."""
    checker = _Checker(database, parameters, None)
    index = {name: x for x, name in enumerate(database.names)}
    problems = []
    for labels in itertools.islice(patterns, 0, None, max(1, len(patterns) // limit)):
        degree = np.full(len(database), UNIT, np.int64)
        for label in labels:
            rows, degrees = checker.column(index[label])
            column = np.zeros(len(database), np.int64)
            column[rows] = degrees
            degree = np.minimum(degree, column)
        if not math.isclose(degree.sum() / UNIT, patterns[labels]["support"], rel_tol=1e-9, abs_tol=1e-9):
            problems.append(f"{' '.join(labels)} has the support {degree.sum() / UNIT}")
    return problems


def coverage(database: FuzzyDatabase, parameters: dict, minimum: int = 14) -> tuple[dict, dict]:
    """All coverage patterns by plain enumeration, on the ``minimum`` strongest labels: (sub-task, patterns)."""
    rows = len(database)
    dense = np.zeros((len(database.names), rows), np.int64)
    dense[database.labels, np.repeat(np.arange(rows), np.diff(database.indptr))] = database.degrees
    total = dense.sum(1)
    order = [x for x in np.argsort(-total, kind="stable").tolist() if total[x] >= _least(parameters["minRF"], rows, UNIT)]
    allowed = Fraction(str(parameters["maxOR"]))
    found, kept = {}, order[:minimum]
    for size in range(1, min(len(kept), parameters.get("maxLength") or len(kept)) + 1):
        for pattern in itertools.combinations(kept, size):
            union, ok = np.zeros(rows, np.int64), True
            for x in pattern:
                ok = ok and int(np.minimum(union, dense[x]).sum()) * allowed.denominator <= allowed.numerator * int(
                    total[x])
                union = np.maximum(union, dense[x])
            if ok and union.sum() >= _least(parameters["minCS"], rows, UNIT):
                found[tuple(sorted(database.names[x] for x in pattern))] = {"coverage": int(union.sum()) / UNIT}
    return {"labels": {database.names[x] for x in kept}, "all": len(kept) == len(order)}, found


def validate(database: FuzzyDatabase, family: str, parameters: dict, patterns: dict, neighbours=None,
             seconds: float | None = 60) -> dict:
    """{status: validated, partial or failed; certificate; checks}."""
    if family == "coverage":
        sub, expected = coverage(database, parameters)
        reported = {k: v for k, v in patterns.items() if sub["labels"] >= set(k)}
        good = reported.keys() == expected.keys() and all(_same(reported[k], expected[k]) for k in expected)
        status = "failed" if not good else "validated" if sub["all"] else "partial"
        return {"status": status, "certificate": "refuted" if not good else "exact" if sub["all"] else "partial",
                "checks": [{"check": f"plain enumeration over the {len(sub['labels'])} strongest labels", "passed": good,
                            "details": f"{len(expected)} patterns expected, {len(reported)} reported"}]}
    proof = certify(database, parameters, patterns, neighbours, seconds)
    checks = [{"check": "each checked pattern and all its extensions, recomputed on the whole database",
               "passed": proof["status"] != "refuted",
               "details": f"{proof['checked']} of {proof['of']} patterns" + "".join(f"; {p}" for p in proof["problems"])}]
    if proof["status"] == "partial":
        problems = recompute(database, parameters, patterns)
        checks.append({"check": "support of up to 200 patterns, recomputed", "passed": not problems,
                       "details": "; ".join(problems[:3]) or "all correct"})
    failed = not all(check["passed"] for check in checks)
    return {"status": "failed" if failed else "validated" if proof["status"] == "exact" else "partial",
            "certificate": "refuted" if failed else proof["status"], "checks": checks}
