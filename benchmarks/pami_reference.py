"""Run PAMI's fuzzy miners and write their patterns as JSON, for comparison with FATHOM.

PYTHONPATH=<PAMI repository> python benchmarks/pami_reference.py <folder>      (in PAMI's own environment)

The folder receives random databases (``<seed>.txt`` and so on) and ``pami.json``.
"""

import contextlib
import importlib
import io
import json
import random
import sys
from pathlib import Path

folder = Path(sys.argv[1])
folder.mkdir(parents=True, exist_ok=True)
MINERS = {
    "FFIMiner": ("fuzzyFrequentPattern", "plain", (3,), dict(numRegions=1)),
    "FFIMiner2": ("fuzzyFrequentPattern", "plain", (0.1,), dict(numRegions=2)),
    "MFFIMiner": ("fuzzyFrequentPattern", "plain", (0.07,), {}),
    "FCPGrowth": ("fuzzyCorrelatedPattern", "quantities", (3, 0.3), dict(numRegions=1)),
    "FPFPMiner": ("fuzzyPeriodicFrequentPattern", "temporal", (2, 30), dict(numRegions=1)),
    "FPPFPMiner": ("fuzzyPartialPeriodicFrequentPattern", "temporal", (2, 4, 5), {}),
    "FPPFPTwoPhase": ("fuzzyPartialPeriodicFrequentPattern", "temporal", (2, 4, 5), {}),
    "F3PMiner": ("fuzzyPartialPeriodicPatterns", "segmented", (3,), dict(numRegions=1)),
    "FFSPMiner": ("fuzzyGeoreferencedFrequentPattern", "plain", ("near", 2), dict(numRegions=1)),
    "FGPFPMiner": ("fuzzyGeoreferencedPeriodicFrequentPattern", "temporal", ("near", 2, 40), dict(numRegions=1)),
    "FuzzyCMine": ("coveragePattern", "plain", (0.1, 0.4, 0.4), {}),
}


def write(seed):
    rng, time = random.Random(seed), 0
    files = {name: open(folder / f"{seed}.{name}", "w") for name in ("plain", "temporal", "quantities", "segmented")}
    for _ in range(80):
        time += rng.choice([1, 1, 2, 5])
        items = rng.sample(range(8), rng.randint(2, 8))
        labels, degrees = [], []
        for i in items:
            d = rng.randint(1, 999) / 1000           # three decimals: hardly any ties between the terms of an item
            two = rng.sample(["Low", "Mid", "High"], 2)
            labels += [f"i{i}.{t}" for t in two]
            degrees += [str(d), str(round(1 - d, 3))]
        left, right = "\t".join(labels), "\t".join(degrees)
        files["plain"].write(f"{left}:{right}\n")
        files["temporal"].write(f"{time}\t{left}:{right}\n")
        files["quantities"].write("\t".join(f"i{i}" for i in items) + ":"
                                  + "\t".join(str(rng.randint(1, 140) / 10) for _ in items) + "\n")
        times = [str(rng.randint(1, 2)) for _ in labels]
        files["segmented"].write("\t".join(times) + f":{left}:{right}\n")
    for file in files.values():
        file.close()
    pairs = {(a, b) for a in range(8) for b in range(a) if rng.random() < .6}
    with open(folder / f"{seed}.near", "w") as out:
        for a in range(8):
            out.write("\t".join([f"i{a}"] + [f"i{b}" for b in range(8) if (a, b) in pairs or (b, a) in pairs]) + "\n")


results = {}
for seed in range(6):
    write(seed)
    for name, (family, kind, arguments, options) in MINERS.items():
        algorithm = name.rstrip("2")
        miner = getattr(importlib.import_module(f"PAMI.{family}.basic.{algorithm}"), algorithm)
        arguments = [str(folder / f"{seed}.near") if a == "near" else a for a in arguments]
        with contextlib.redirect_stdout(io.StringIO()):
            m = miner(str(folder / f"{seed}.{kind}"), *arguments, **options)
            m.mine()
        found = []
        for pattern, measures in m.getPatterns().items():
            labels = sorted(pattern.split("\t") if isinstance(pattern, str) else pattern)
            found.append([labels, [float(x) for x in (measures if isinstance(measures, (list, tuple)) else [measures])]])
        results[f"{seed} {name}"] = sorted(found)
(folder / "pami.json").write_text(json.dumps(results))
print({k: len(v) for k, v in results.items()})
