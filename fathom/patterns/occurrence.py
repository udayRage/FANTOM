"""Patterns by how often their labels occur together. Works for every kind of database."""

from fathom.data.database import FuzzyDatabase
from fathom.engine.patternSet import PatternSet
from fathom.engine.search import mine


def frequent(database: FuzzyDatabase, minSup, **options) -> PatternSet:
    """Fuzzy frequent patterns. Replaces MFFIMiner, and FFIMiner with ``termsPerItem=1``."""
    return mine(database, minSup, **options)


def correlated(database: FuzzyDatabase, minSup, minAllConf, **options) -> PatternSet:
    """Fuzzy correlated patterns. Replaces FCPGrowth with ``termsPerItem=1`` and :data:`fathom.fuzzify.CLASSIC`."""
    return mine(database, minSup, minAllConf=minAllConf, **options)
