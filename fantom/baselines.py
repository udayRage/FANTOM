"""Slower methods with the same result, for experiments that measure what a pruning technique gains."""

import numpy as np

from fantom.data.database import FuzzyDatabase
from fantom.engine.fixedPoint import amount
from fantom.engine.search import mine


def twoPhase(database: FuzzyDatabase, minSup, maxIAT, minPS, **options) -> dict[tuple[str, ...], dict[str, float]]:
    """Partial periodic-frequent patterns by filtering all frequent patterns afterwards (PAMI's FPPFPTwoPhase)."""
    least = amount("minPS", minPS, max(len(database) - 1, 0))
    column = {name: i for i, name in enumerate(database.names)}
    rowOf = np.repeat(np.arange(len(database)), np.diff(database.indptr))
    rows = [np.flatnonzero(np.bincount(rowOf[database.labels == i], minlength=len(database))) for i in column.values()]
    found = {}
    for labels, measures in mine(database, minSup, **options):
        common = rows[column[labels[0]]]
        for label in labels[1:]:
            common = np.intersect1d(common, rows[column[label]], assume_unique=True)
        periodic = int(np.count_nonzero(np.diff(database.stamps[common]) <= maxIAT))
        if periodic >= least:
            found[labels] = measures | {"periodicSupport": periodic}
    return found
