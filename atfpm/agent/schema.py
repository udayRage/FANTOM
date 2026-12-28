"""The machine-readable parameters: what a mining task needs, and which execution settings may be tuned.

The two groups are kept strictly apart. *Mining* parameters define the patterns: only the user, or an approved advice,
sets them. *Execution* settings change nothing but the runtime and the memory: only they are learned.
"""

import itertools
import math
from dataclasses import asdict

from atfpm.data.database import FuzzyDatabase, Kind
from atfpm.engine.execution import Execution

REQUIRED = {                                         # family -> compulsory parameters; minSup can be advised
    "frequent": ("minSup",), "correlated": ("minSup", "minAllConf"), "periodic": ("minSup", "maxPer"),
    "partiallyPeriodic": ("minSup", "maxIAT", "minPS"), "segmentPeriodic": ("minSup",),
    "georeferenced": ("minSup", "neighbours"), "georeferencedPeriodic": ("minSup", "neighbours", "maxPer"),
    "coverage": ("minRF", "minCS", "maxOR")}
DESCRIPTIONS = {
    "frequent": "fuzzy items that often occur together", "correlated": "frequent, and rarely apart from each other",
    "periodic": "frequent, and never absent for longer than maxPer",
    "partiallyPeriodic": "frequent, and back within maxIAT at least minPS times",
    "segmentPeriodic": "events at fixed positions of a segment, such as hours of a day, that recur in many segments",
    "georeferenced": "frequent, at locations that are neighbours", "coverage": "items that together cover most rows",
    "georeferencedPeriodic": "georeferenced and periodic"}
COOCCURRENCE = ("minSup", "minAllConf", "maxPer", "maxIAT", "minPS", "neighbours", "termsPerItem", "maxLength")
WHOLE = ("maxPer", "maxIAT", "termsPerItem", "maxLength")

SPACE = {                                            # setting -> (values, condition under which it has an effect)
    "workers": ((1, 2, 4, 8, 16, 32, 64), None),
    "chunksPerWorker": ((4, 16, 32, 128), lambda c: c["workers"] > 1),
    "join": (("auto", "row", "column"), None),
    "rowCost": ((0.25, 0.5, 1.0, 2.0, 4.0), lambda c: c["join"] == "auto"),
    "gallop": ((0, 4, 16, 64), None),
    "restingBound": ((True, False), None),
    "order": (("support", "count"), None)}


def taskProblems(family: str, parameters: dict, database: FuzzyDatabase | None = None) -> tuple[list[str], list[str]]:
    """(missing parameters, problems); minSup is among the missing ones if it is not given."""
    if family not in REQUIRED:
        return [], [f"unknown family {family!r}; choose one of {', '.join(REQUIRED)}"]
    missing = [name for name in REQUIRED[family] if parameters.get(name) is None]
    allowed = (*REQUIRED[family], "maxLength") if family == "coverage" else COOCCURRENCE
    problems = [f"{name} is no parameter of {family} patterns" for name in parameters if name not in allowed]
    if database is not None:
        timed = [name for name in ("maxPer", "maxIAT", "minPS") if parameters.get(name) is not None or name in missing]
        if timed and database.kind is not Kind.temporal:
            problems.append(f"{', '.join(timed)} need timestamps, but the database is {database.kind}")
        if family == "segmentPeriodic" and database.kind is not Kind.segmented:
            problems.append(f"segmentPeriodic patterns need a segmented database, but this one is {database.kind}")
    return missing, problems


def defaultExecution(workers: int) -> Execution:
    """The settings that are used without any experience."""
    return Execution(workers=workers)


def canonical(settings: Execution | dict) -> dict:
    """The settings with None for those that have no effect, so that equivalent settings are equal."""
    found = asdict(settings) if isinstance(settings, Execution) else dict(settings)
    return {name: found[name] if condition is None or condition(found) else None
            for name, (_, condition) in SPACE.items()}


def toExecution(settings: dict) -> Execution:
    """The settings as an :class:`Execution`; None stands for a default."""
    return Execution(**{name: value for name, value in settings.items() if value is not None})


def candidates(maxWorkers: int) -> list[dict]:
    """All settings that differ in effect, with at most ``maxWorkers`` threads."""
    found = {}
    for values in itertools.product(*(options for options, _ in SPACE.values())):
        settings = dict(zip(SPACE, values))
        if settings["workers"] <= maxWorkers:
            settings = canonical(settings)
            found[tuple(settings.values())] = settings
    return list(found.values())


def encode(settings: dict) -> list[float]:
    """Numbers for the models; -1 stands for a setting without effect."""
    log = lambda x: -1.0 if x is None else math.log2(x) if x else -1.0
    return [log(settings["workers"]), log(settings["chunksPerWorker"]), float(settings["join"] == "row"),
            float(settings["join"] == "column"), -9.0 if settings["rowCost"] is None else math.log2(settings["rowCost"]),
            log(settings["gallop"]), float(settings["restingBound"]), float(settings["order"] == "count")]
