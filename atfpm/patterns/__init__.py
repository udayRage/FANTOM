"""The pattern families, arranged by the question that they answer."""

from atfpm.patterns.cover import coverage
from atfpm.patterns.occurrence import correlated, frequent
from atfpm.patterns.space import georeferenced, georeferencedPeriodic
from atfpm.patterns.time import partiallyPeriodic, periodic, segmentPeriodic

__all__ = ["correlated", "coverage", "frequent", "georeferenced", "georeferencedPeriodic", "partiallyPeriodic",
           "periodic", "segmentPeriodic"]
