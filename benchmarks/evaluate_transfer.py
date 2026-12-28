"""Does the transfer help on a source that it has never seen? Leave one source out, train on the others, and compare.

    python benchmarks/evaluate_transfer.py [spatial]Execution|[spatial]Threshold a.sqlite b.sqlite [name=/path/to/database ...] [@source ...]

``@source`` restricts the evaluation to some of the sources, so that parts can run at the same time.

execution: replayed on the measured runs. For every task of the held-out source each method chooses one of the
    settings that were measured for it. Costs are relative to the reference (one thread, default settings).
threshold: new databases of the held-out source; the number of runs until minSup gives a wanted number of patterns.
"""

import itertools
import json
import math
import random
import sys
import time
from collections import defaultdict

import numpy as np

from build_experience import block, nearby
from fathom import MiningStopped, mine
from fathom.agent import features as meta
from fathom.agent.agents import ConfigurationAgent
from fathom.agent.experience import Experience
from fathom.agent.schema import encode
from fathom.agent.transfer import ExecutionTransfer, ThresholdTransfer, _balance, _forest, _predict, reference, \
    searchThreshold
from fathom.data.synthetic import FAMILIES, familyDatabase


def execution(runs, everything):
    print(f"{'held out':12} tasks known | geometric mean of runtime / reference: transfer, no features, random, best | "
          "slower than reference by >5%")
    total = defaultdict(list)
    for source in dict.fromkeys(r["source"] for r in runs):
        train = [r for r in everything if r["source"] != source]
        model = ExecutionTransfer(train)
        tasks = defaultdict(list)
        compared = {r["task"] for r in runs if r["execution"] != reference()}
        for r in runs:
            if r["source"] == source and r["task"] in compared and r["status"] == "ok":
                tasks[r["task"]].append(r)
        # the simple rival: the same runs, but the model does not see the dataset
        anchors = {r["task"]: r["seconds"] for r in train if r["execution"] == reference() and r["status"] == "ok"}
        usable = [r for r in train if r["status"] == "ok" and r["task"] in anchors
                  and r["searchMemoryMB"]]
        blind = _forest([encode(r["execution"]) for r in usable],
                        [math.log(r["seconds"] / anchors[r["task"]]) for r in usable], _balance([r["source"] for r in usable]))
        found, known = defaultdict(list), 0
        for members in tasks.values():
            base = [r["seconds"] for r in members if r["execution"] == reference()]
            others = [r for r in members if r["execution"] != reference()]
            if not base or not others:
                continue
            base = float(np.median(base))
            ratio = np.array([r["seconds"] / base for r in others] + [1.0])
            settings = [r["execution"] for r in others] + [reference()]
            features = members[0]["features"]
            mean, spread = model.predict(features, settings)
            value = mean + 0.5 * spread
            i = int(np.argmin(value))
            inside = model.knows(features)
            known += inside
            found["transfer"].append(ratio[i] if inside and value[i] <= math.log(0.95) else 1.0)
            found["blind"].append(ratio[int(np.argmin(_predict(blind, [encode(s) for s in settings])[0]))])
            found["random"].append(float(np.exp(np.log(ratio).mean())))
            found["best"].append(ratio.min())
            found["seconds"].append(base)
        mean = lambda x: math.exp(np.mean(np.log(x)))
        slower = lambda x: sum(v > 1.05 for v in x)
        print(f"{source:12} {len(found['best']):5} {known:5} | " + "  ".join(f"{mean(found[k]):.3f}" for k in (
            "transfer", "blind", "random", "best")) + f" | {slower(found['transfer'])} vs {slower(found['blind'])}")
        for k, v in found.items():
            total[k] += v
    print(f"{'all':12} {len(total['best']):5}       | " + "  ".join(f"{mean(total[k]):.3f}" for k in (
        "transfer", "blind", "random", "best")) + f" | {slower(total['transfer'])} vs {slower(total['blind'])}")
    s = np.array(total["seconds"])
    for low, high in ((0, 0.05), (0.05, 0.5), (0.5, 99)):
        i = (s >= low) & (s < high)
        if i.any():
            print(f"  reference {low}-{high} s: {i.sum()} tasks, " + "  ".join(
                f"{k} {mean(np.array(total[k])[i]):.3f}" for k in ("transfer", "blind", "best")))


def threshold(runs, files, only, spatial):
    print(f"{'held out':12} goal met by both/tried | runs until the goal is met: transfer, bisection | started with a transferred curve")
    total = defaultdict(list)
    for source in only or dict.fromkeys(r["source"] for r in runs):
        began, rng, found = time.monotonic(), random.Random("test" + source), defaultdict(list)
        agent = ConfigurationAgent.__new__(ConfigurationAgent)
        agent.runs = [r for r in runs if r["source"] != source]
        agent._thresholds, agent._execution = ThresholdTransfer(agent.runs), None
        if source in files:
            with open(files[source], encoding="utf-8") as text:
                lines = list(itertools.islice(text, 3000))
        tried = 0
        while time.monotonic() - began < (45 if source in files else 14):
            database = block(lines, rng) if source in files else familyDatabase(
                source, int(10 ** rng.uniform(2.7, 3.8)), int(10 ** rng.uniform(1.2, 2)), rng.randrange(10**6))
            constraint = rng.choice([{}, {"maxPer": max(2, int(database.stamps[-1]) // 5)}, {"minAllConf": 0.2}])
            neighbours = nearby(database, rng) if spatial else None
            goal = rng.choice([50, 500, 5000])

            def measure(value):
                try:
                    return len(mine(database, value, **constraint, timeout=2, maxPatterns=20 * goal, workers=1,
                                    neighbours=neighbours))
                except MiningStopped:
                    return None
            tried += 1
            grid, curve, _ = agent.curve(database, "georeferenced" if spatial else "frequent", constraint, neighbours)
            high = int(np.bincount(database.labels, database.degrees).max() / 10**9)
            bounds, runsOf = (goal / 1.3, goal * 1.3), []
            for g, c in ((grid, curve), (None, None)):
                value, trail = searchThreshold(measure, 1, max(high, 1), bounds, g, c, 14)
                runsOf.append(len(trail) if value else None)
            if None not in runsOf:                   # otherwise no integer minSup gives this number
                found["transfer"].append(runsOf[0])
                found["bisection"].append(runsOf[1])
                found["used"].append(curve is not None)
        if found["used"]:
            print(f"{source:12} {len(found['used']):3}/{tried:3} | {np.mean(found['transfer']):.2f}  {np.mean(found['bisection']):.2f} | "
                  f"{sum(found['used'])}", flush=True)
        for k, v in found.items():
            total[k] += v
    print(f"{'all':12} {len(total['used']):5} | {np.mean(total['transfer']):.2f}  {np.mean(total['bisection']):.2f} | "
          f"{sum(total['used'])}")


if __name__ == "__main__":
    kind, *rest = sys.argv[1:]
    only = [x[1:] for x in rest if x.startswith("@")]
    rest = [x for x in rest if not x.startswith("@")]
    files = dict(x.split("=", 1) for x in rest if "=" in x)
    runs = [r for path in rest if "=" not in path for r in Experience(path).runs(packaged=False)]
    print(len(runs), "runs", json.dumps({s: sum(r["status"] == s for r in runs) for s in {r["status"] for r in runs}}))
    execution([r for r in runs if r["features"]["spatial"] == kind.startswith("spatial")], runs) if (
        kind.lower().endswith("execution")) else threshold(runs, files, only, kind.startswith("spatial"))
