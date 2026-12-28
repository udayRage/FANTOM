"""The pattern families, arranged by the question that they answer."""

from fantom.patterns.cover import coverage
from fantom.patterns.occurrence import correlated, frequent
from fantom.patterns.space import georeferenced, georeferencedPeriodic
from fantom.patterns.time import partiallyPeriodic, periodic, segmentPeriodic

__all__ = ["correlated", "coverage", "frequent", "georeferenced", "georeferencedPeriodic", "partiallyPeriodic",
           "periodic", "segmentPeriodic"]
