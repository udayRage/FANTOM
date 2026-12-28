"""Collect the experience from which ATFPM transfers: many tasks, each run with several execution settings.

    python benchmarks/build_experience.py settings out.sqlite independent groups skewed
    python benchmarks/build_experience.py settings out.sqlite name=/path/to/fuzzy/database
    python benchmarks/build_experience.py thresholds out.sqlite groups ...

``settings`` runs few tasks with many execution settings, ``thresholds`` many tasks with the default settings only.
``spatialSettings`` and ``spatialThresholds`` do the same with neighbourhoods.

A source is a family of synthetic databases, or a file of which random blocks of rows and items are used. Every task
gets a minSup that leads to a chosen order of magnitude of patterns, so that no task is trivial or endless.
"""

import itertools
import os
import random
import sys
import tempfile
import time

import numpy as np

from atfpm import FuzzyDatabase, MiningStopped, Neighbours, mine
from atfpm.agent.agents import taskId
from atfpm.agent.execution import Session
from atfpm.agent.experience import Experience
from atfpm.agent.features import features
from atfpm.agent.schema import candidates
from atfpm.agent.transfer import reference, searchThreshold
from atfpm.data.synthetic import FAMILIES, familyDatabase

DATABASES, SETTINGS, WORKERS, LIMIT = 5, 9, 4, 6.0


def block(lines, rng):
    """A random block of consecutive rows, with a random run of items."""
    rows = rng.randint(300, min(3000, len(lines)))
    first = rng.randint(0, len(lines) - rows)
    database = FuzzyDatabase._parse(lines[first:first + rows], "\t", 0)
    items = len(database.itemNames)
    wanted = rng.randint(min(40, items), min(300, items))
    low = rng.randint(0, items - wanted)
    keep = (database.itemOf[database.labels] >= low) & (database.itemOf[database.labels] < low + wanted)
    used, labels = np.unique(database.labels[keep], return_inverse=True)
    ends = np.r_[0, np.cumsum(keep)][database.indptr]
    return FuzzyDatabase(database.kind, tuple(database.names[x] for x in used), ends, labels, database.degrees[keep],
                         database.stamps - database.stamps[0] + 1)


def nearby(database, rng):
    """Neighbours by distance, or on a line if the items have no coordinates."""
    if "Point(" in database.itemNames[0]:
        return Neighbours.fromCoordinates(database.itemNames, rng.choice([20, 40, 80]))
    items, reach = database.itemNames, rng.randint(2, max(3, len(database.itemNames) // 4))
    return Neighbours({x: [y for j, y in enumerate(items) if 0 < abs(i - j) <= reach] for i, x in enumerate(items)})


def tasks(database, rng, neighbours=None):
    span = int(database.stamps[-1])
    extra = [{}, {"maxPer": rng.randint(max(span // 20, 2), max(span // 3, 3))}, {"minAllConf": rng.choice([0.2, 0.4])},
             {"maxIAT": rng.randint(2, 12), "minPS": rng.choice([0.01, 0.05])}]
    for goal, constraint in zip((100, 2000, 40000), [{}, *rng.sample(extra, 2)]):
        def measure(value):
            try:
                return len(mine(database, value, **constraint, timeout=2, maxPatterns=20 * goal, workers=1,
                                neighbours=neighbours))
            except MiningStopped:
                return None
        value, _ = searchThreshold(measure, 1, len(database), (goal // 3, goal * 3), rounds=14)
        if value:
            yield {"minSup": round(value / len(database), 6)} | constraint


def openSource(source):
    """(name, function that returns a new database)"""
    rng = random.Random(source)
    name, _, file = source.partition("=")
    if not file:
        return name, rng, lambda top: familyDatabase(name, int(10 ** rng.uniform(2.7, top)), int(10 ** rng.uniform(1.2, 2.3)),
                                                     rng.randrange(10**6))
    with open(file, encoding="utf-8") as text:
        lines = list(itertools.islice(text, 3000))
    return name, rng, lambda top: block(lines, rng)


def settings(experience, source, spatial=False):
    options = candidates(WORKERS)
    name, rng, new = openSource(source)
    for number in range(DATABASES):
        database = new(4.3)
        neighbours = nearby(database, rng) if spatial else None
        family = "georeferenced" if spatial else "frequent"
        with tempfile.TemporaryDirectory() as folder:
            binary = os.path.join(folder, "d.npz")
            database.saveBinary(binary)
            with Session(binary, neighbours) as session:
                for parameters in tasks(database, rng, neighbours):
                    task, digests = taskId(database, family, parameters, neighbours), set()
                    found = features(database, family, parameters, neighbours)
                    for setting in [reference(), *rng.sample(options, SETTINGS), reference()]:
                        result = session.run(family, parameters, setting, LIMIT, 4096)
                        experience.add(task, name, family, parameters, found, setting, result)
                        digests.add(result.get("digest"))
                    assert len(digests - {None}) <= 1, "two settings gave different patterns"
                    print(name, number, len(database), len(database.names), parameters, result.get("patterns"),
                          result.get("seconds"), flush=True)


def thresholds(experience, source, spatial=False, seconds=25, each=6):
    name, rng, new = openSource(source)
    began, number = time.monotonic(), 0
    while time.monotonic() - began < seconds:
        database = new(3.7)
        neighbours = nearby(database, rng) if spatial else None
        family = "georeferenced" if spatial else "frequent"
        span = int(database.stamps[-1])
        constraint = rng.choice([{}, {}, {"maxPer": rng.randint(max(span // 20, 2), max(span // 3, 3))},
                                 {"minAllConf": rng.choice([0.1, 0.2, 0.4])},
                                 {"maxIAT": rng.randint(2, 12), "minPS": rng.choice([0.01, 0.05])}])
        top = np.bincount(database.labels, database.degrees).max() / 1e9 / len(database)
        for share in sorted((top * 10 ** rng.uniform(-2.5, 0) for _ in range(each)), reverse=True):
            parameters = {"minSup": min(1.0, round(max(share, 1 / len(database)), 6))} | constraint
            try:
                found = mine(database, **parameters, neighbours=neighbours, workers=1, timeout=1.5,
                             maxPatterns=2_000_000)
            except MiningStopped:
                break                                # lower thresholds give still more patterns
            experience.add(taskId(database, family, parameters, neighbours), name, family, parameters,
                           features(database, family, parameters, neighbours), reference(), {"status": "ok", "patterns": len(found), "seconds": found.runtime})
        number += 1
    print(name, number, "databases", flush=True)


if __name__ == "__main__":
    kind, path, *sources = sys.argv[1:]
    for source in sources or FAMILIES:
        {"settings": settings, "thresholds": thresholds}[kind.removeprefix("spatial").lower()](
            Experience(path), source, kind.startswith("spatial"))
