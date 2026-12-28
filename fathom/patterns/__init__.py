"""The pattern families, arranged by the question that they answer."""

from fathom.patterns.cover import coverage
from fathom.patterns.occurrence import correlated, frequent
from fathom.patterns.space import georeferenced, georeferencedPeriodic
from fathom.patterns.time import partiallyPeriodic, periodic, segmentPeriodic

__all__ = ["correlated", "coverage", "frequent", "georeferenced", "georeferencedPeriodic", "partiallyPeriodic",
           "periodic", "segmentPeriodic"]
