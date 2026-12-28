"""Patterns by how often their labels occur together. Works for every kind of database."""

from fantom.data.database import FuzzyDatabase
from fantom.engine.patternSet import PatternSet
from fantom.engine.search import mine


def frequent(database: FuzzyDatabase, minSup, **options) -> PatternSet:
    """Fuzzy frequent patterns. Replaces MFFIMiner, and FFIMiner with ``termsPerItem=1``."""
    return mine(database, minSup, **options)


def correlated(database: FuzzyDatabase, minSup, minAllConf, **options) -> PatternSet:
    """Fuzzy correlated patterns. Replaces FCPGrowth with ``termsPerItem=1`` and :data:`fantom.fuzzify.CLASSIC`."""
    return mine(database, minSup, minAllConf=minAllConf, **options)
