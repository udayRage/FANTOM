"""Run every database under different configurations, and write one row per run: the features of the data, the thresholds, the
settings and what they cost.

    python -m atfpm.agent.collect a.txt b.txt --minSup 0.1 0.05 --workers 1 2 4 --output runs.csv
    python -m atfpm.agent.collect a.txt --minSup 0.05 --maxPer 100 --random 10 --output runs.csv
    python -m atfpm.agent.collect a.txt --minRF 0.1 --minCS 0.5 --maxOR 0.5 --workers 1 2 4 --output coverage.csv

Every combination of the given thresholds is one task. A task is run with one thread and the default settings, with every
number of ``--workers``, and with ``--random`` other settings. The runs also become experience for the agents.
"""

import argparse
import csv
import itertools
import json
import sys

from atfpm.agent.agent import AtfpmAgent, Policy
from atfpm.agent.features import freeCpus
from atfpm.agent.schema import COOCCURRENCE, REQUIRED, canonical
from atfpm.agent.transfer import reference
from atfpm.data.database import FuzzyDatabase
from atfpm.engine.execution import optionalFeatures

THRESHOLDS = [*(name for name in COOCCURRENCE if name != "neighbours"), *REQUIRED["coverage"]]


def rows(runs: list[dict], names: dict[str, str] | None = None) -> list[dict]:
    """The runs as a table. ``names`` gives the databases (``source``) readable names.

    ``optimal`` marks the fastest successful run of a task, ``speedup`` is the runtime with one thread and the default settings
    divided by that of the run, and ``efficiency`` the speedup per thread."""
    base, best = {}, {}
    for run in runs:
        if run["status"] == "ok" and run["seconds"]:
            if run["execution"] == reference():
                base[run["task"]] = min(run["seconds"], base.get(run["task"], float("inf")))
            if run["seconds"] < best.get(run["task"], (float("inf"),))[0]:
                best[run["task"]] = run["seconds"], id(run)
    table = []
    for run in runs:
        f, execution, seconds = run["features"], run["execution"], run["seconds"]
        length = 10 ** f["rowLength"]
        speedup = base[run["task"]] / seconds if run["task"] in base and seconds else None
        workers = execution.get("workers")
        optional = run["optional"] or optionalFeatures(run["parameters"] or {}, execution)
        table.append({
            "dataset": (names or {}).get(run["source"], run["source"]), "family": run["family"], "user": run["user"],
            "algorithm": run["algorithm"], "transactions": round(10 ** f["rows"]), "uniqueItems": round(10 ** f["items"]),
            "uniqueLabels": round(10 ** f["labels"]), "averageLength": round(length, 4),
            "lengthVariance": round((f["rowLengthCv"] * length) ** 2, 4), "sparsity": round(1 - f["density"], 6),
            "frequencyGini": f["supportGini"], "frequencyEntropy": f["supportEntropy"], "frequencySkew": f["supportSkew"],
            **{name: (run["parameters"] or {}).get(name) for name in THRESHOLDS},
            "neighbours": round(f["neighbours"], 4) if f["spatial"] else None,
            **{name: value for name, value in execution.items()},
            "optionalOn": " ".join(k for k, on in optional.items() if on),
            "optionalOff": " ".join(k for k, on in optional.items() if not on),
            "load": f["load"], **(run["hardware"] or {"usableThreads": f["cpus"], "memoryGB": f["memoryGB"]}),
            "limits": json.dumps(run["limits"]),
            "chosenBy": json.dumps(run["chosenBy"]), "recommended": json.dumps(run["recommended"]),
            "accepted": run["accepted"], "validation": run["validation"], "status": run["status"],
            "success": run["status"] == "ok", "patterns": run["patterns"], "runtime": seconds,
            "cpuSeconds": run["cpuSeconds"], "peakMemoryMB": run["peakMemoryMB"], "searchMemoryMB": run["searchMemoryMB"],
            "communicationMB": run["communicationMB"], "energyJoule": run["energyJoule"],
            "speedup": None if speedup is None else round(speedup, 4),
            "efficiency": None if speedup is None or not workers else round(speedup / workers, 4),
            "optimal": best.get(run["task"], (0, None))[1] == id(run)})
    return table


def write(table: list[dict], path) -> None:
    """Write the table as CSV; an unknown value is empty."""
    names = list(dict.fromkeys(name for row in table for name in row))
    with open(path, "w", newline="", encoding="utf-8") as file:
        out = csv.DictWriter(file, names)
        out.writeheader()
        out.writerows(table)


def collect(databases: dict[str, FuzzyDatabase], thresholds: dict[str, list], family: str = "frequent", *, neighbours=None,
            workers=(1,), random: int = 0, agent: AtfpmAgent | None = None) -> list[dict]:
    """Run all configurations and return the table. ``thresholds`` holds the values to be tried for each threshold."""
    agent = agent or AtfpmAgent(policy=Policy(maxWorkers=max(workers)))
    first = max((number for number, _ in agent.experience.numbered()), default=0)
    names, tasks = {}, set()
    settings = [canonical(reference() | {"workers": n, "chunksPerWorker": 32}) for n in workers]
    others = [x for x in agent.configuration.settings(max(workers), family) if x not in settings]
    for name, database in databases.items():
        names[agent._source(database)] = name
        for values in itertools.product(*thresholds.values()):
            import random as chance
            more = chance.Random(0).sample(others, min(random, len(others)))
            tasks.add(agent.learn(database, dict(zip(thresholds, values)), family, neighbours=neighbours,
                                  settings=settings + more)["task"])
    return rows([run for _, run in agent.experience.numbered(first) if run["task"] in tasks], names)


def main(arguments=None) -> int:
    """Run the command line and return its exit status."""
    from atfpm.agent.__main__ import number
    parser = argparse.ArgumentParser(prog="python -m atfpm.agent.collect", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("databases", nargs="+")
    for name in THRESHOLDS:
        parser.add_argument(f"--{name}", type=number, nargs="+", metavar="VALUE")
    parser.add_argument("--family", choices=list(REQUIRED), help="by default the thresholds decide")
    parser.add_argument("--neighbours", metavar="FILE")
    parser.add_argument("--sep", default="\t")
    parser.add_argument("--workers", type=int, nargs="+", default=[1], metavar="N", help="numbers of threads")
    parser.add_argument("--random", type=int, default=0, metavar="N", help="so many other settings, chosen at random")
    parser.add_argument("--seconds", type=float, default=300, help="limit of one run (default: %(default)s)")
    parser.add_argument("--memory", type=float, default=4096, metavar="MB", help="limit of one run (default: %(default)s)")
    parser.add_argument("--user", help="name that is stored with the runs, only on this computer")
    parser.add_argument("--output", default="runs.csv", metavar="FILE")
    options = parser.parse_args(arguments)
    thresholds = {name: getattr(options, name) for name in THRESHOLDS if getattr(options, name)}
    if max(options.workers) > freeCpus():
        print(f"warning: only about {freeCpus()} CPUs are free, so that runs with more threads are not measured fairly",
              file=sys.stderr)
    family = options.family or (
        "coverage" if "minRF" in thresholds else "partiallyPeriodic" if "maxIAT" in thresholds else
        ("georeferencedPeriodic" if options.neighbours else "periodic") if "maxPer" in thresholds else
        "georeferenced" if options.neighbours else "correlated" if "minAllConf" in thresholds else "frequent")
    try:
        neighbours = None
        if options.neighbours:
            from atfpm.data.neighbours import Neighbours
            neighbours = Neighbours.fromFile(options.neighbours, options.sep)
        agent = AtfpmAgent(policy=Policy(maxWorkers=max(options.workers), maxSeconds=options.seconds,
                                         maxMemoryMB=options.memory), user=options.user)
        table = collect({path: FuzzyDatabase.fromFile(path, options.sep) for path in options.databases}, thresholds, family,
                        neighbours=neighbours, workers=options.workers, random=options.random, agent=agent)
        write(table, options.output)
    except (OSError, ValueError, RuntimeError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(f"{len(table)} runs in {options.output}, {sum(not row['success'] for row in table)} of them failed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
