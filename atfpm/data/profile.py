"""The characteristics of a fuzzy database, and which parameters they make compulsory, optional or meaningless."""

import re
from dataclasses import dataclass
from enum import StrEnum

import numpy as np

from atfpm.data.database import FuzzyDatabase, Kind, splitLabel
from atfpm.engine import kernels
from atfpm.engine.fixedPoint import UNIT

_POINT = re.compile(r"\(\s*-?\d+(\.\d+)?[\s,]+-?\d+(\.\d+)?\s*\)")


@dataclass(frozen=True, slots=True)
class Profile:
    """Statistics of a database; see :func:`profile`."""

    kind: Kind
    rows: int
    items: int
    labels: int
    entries: int
    density: float                                   # share of the cells rows x items that are filled
    rowLength: tuple[int, float, int]                # labels per row: smallest, mean, largest
    termsPerItem: int                                # largest number of terms of an item
    terms: dict[str, int]                            # term -> number of items that use it
    largestSupport: float
    hasCoordinates: bool
    distinctStamps: bool | None = None               # the rest describes the timestamps
    span: tuple[int, int] | None = None
    typicalGap: float | None = None
    largestGap: int | None = None


def profile(database: FuzzyDatabase) -> Profile:
    """The size, density, terms and time gaps of a database."""
    lengths = np.diff(database.indptr)
    rows, items = len(database), len(database.itemNames)
    support = kernels.labelStatistics(database.indptr, database.labels, database.degrees, len(database.names),
                                      np.empty(0, np.int64), 0, kernels.OFF)[0]
    terms = {}
    for name in database.names:
        if term := splitLabel(name)[1]:
            terms[term] = terms.get(term, 0) + 1
    row = np.repeat(np.arange(rows), lengths)
    cells = len(np.unique(row * max(items, 1) + database.itemOf[database.labels])) if len(database.labels) else 0
    time = {}
    if database.kind is Kind.temporal and rows:
        gaps = np.diff(database.stamps)
        time = {"span": (int(database.stamps[0]), int(database.stamps[-1])), "distinctStamps": bool((gaps > 0).all()),
                "typicalGap": float(np.median(gaps)) if len(gaps) else None,
                "largestGap": int(gaps.max()) if len(gaps) else None}
    return Profile(database.kind, rows, items, len(database.names), len(database.labels),
                   cells / (rows * items) if rows * items else 0.0,
                   (int(lengths.min()), float(lengths.mean()), int(lengths.max())) if rows else (0, 0.0, 0),
                   int(np.bincount(database.itemOf).max()) if items else 0, terms,
                   int(support.max()) / UNIT if len(support) else 0.0,
                   any(_POINT.search(name) for name in database.itemNames[:100]), **time)


class Status(StrEnum):
    """Whether a parameter is needed or can be used."""

    compulsory = "compulsory"                        # always needed
    optional = "optional"                            # meaningful for this database
    unavailable = "unavailable"                      # this database lacks what the parameter needs


@dataclass(frozen=True, slots=True)
class Parameter:
    """A parameter of :func:`atfpm.mine`, its status for a database, and the reason."""

    name: str
    status: Status
    reason: str


def parameters(database: FuzzyDatabase) -> list[Parameter]:
    """What :func:`atfpm.mine` needs, and what it can use, for this database."""
    p = profile(database)
    found = [Parameter("minSup", Status.compulsory, f"defines a pattern; the largest support is {p.largestSupport:g}")]
    add = lambda name, usable, yes, no: found.append(
        Parameter(name, Status.optional if usable else Status.unavailable, yes if usable else no))
    timed = p.kind is Kind.temporal
    noTime = f"the database is {p.kind} and has no timestamps"
    gap = f"gaps between rows: typically {p.typicalGap:g}, at most {p.largestGap}" if p.typicalGap is not None else ""
    add("maxPer", timed, f"full periodicity; {gap}", noTime)
    add("maxIAT + minPS", timed and p.distinctStamps, f"partial periodicity, always given together; {gap}",
        "some rows share a timestamp" if timed else noTime)
    found.append(Parameter("neighbours", Status.optional, "the items carry coordinates; give their neighbourhood to "
                           "find spatial patterns" if p.hasCoordinates else
                           "no coordinates were recognised in the items; use it only if you know their neighbourhood"))
    add("minAllConf", p.items > 1, "removes patterns whose items occur together only because one is very common",
        "the database has one item")
    add("termsPerItem", p.termsPerItem > 1, f"items have up to {p.termsPerItem} terms; 1 is faster but loses patterns",
        "every item has one term")
    add("maxLength", p.items > 1, f"rows have {p.rowLength[1]:.1f} labels on average", "the database has one item")
    return found
