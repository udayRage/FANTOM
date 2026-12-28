"""Patterns by where they occur: all items of a pattern are neighbours of each other."""

from fathom.data.database import FuzzyDatabase
from fathom.data.neighbours import Neighbours
from fathom.engine.patternSet import PatternSet
from fathom.engine.search import mine


def georeferenced(database: FuzzyDatabase, neighbours: Neighbours, minSup, **options) -> PatternSet:
    """Fuzzy georeferenced frequent patterns. Replaces FFSPMiner with ``termsPerItem=1``."""
    return mine(database, minSup, neighbours=neighbours, **options)


def georeferencedPeriodic(database: FuzzyDatabase, neighbours: Neighbours, minSup, maxPer, **options) -> PatternSet:
    """Fuzzy georeferenced periodic-frequent patterns. Replaces FGPFPMiner with ``termsPerItem=1``."""
    return mine(database, minSup, neighbours=neighbours, maxPer=maxPer, **options)
