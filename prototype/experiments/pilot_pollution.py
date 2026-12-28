"""Pilot: how many fuzzy patterns of PM2.5 depend on the exact position of the category boundaries?

python experiments/pilot_pollution.py pollutionDataFrame.csv
"""
import argparse
import time

import numpy as np
import pandas as pd

from fantom import Partition, mine

# categories of the map legend of Soramame; a boundary lies midway between adjacent integer limits
TERMS = ("0-10", "11-15", "16-35", "36-50", "51-70", "71+")
BOUNDS = (10.5, 15.5, 35.5, 50.5, 70.5)

parser = argparse.ArgumentParser()
parser.add_argument("file")
parser.add_argument("--sensors", type=int, default=12)
parser.add_argument("--every", type=int, default=6, help="use every n-th hour")
parser.add_argument("--seeds", type=int, default=3)
parser.add_argument("--minSup", type=float, nargs="+", default=[0.05, 0.1])
options = parser.parse_args()

frame = pd.read_csv(options.file, index_col=0).drop(columns="TimeStamp")
frame = frame[[c for c in frame.columns if not c.startswith("Unnamed")]].iloc[::options.every]
frame = frame.where((frame >= 0) & (frame <= 500))    # sentinels such as -10000 and 65535, and negative readings
frame = frame.loc[:, frame.notna().mean() >= 0.8]
print(f"{len(frame)} rows, {frame.shape[1]} sensors with at least 80% valid readings")
print("seed minSup shift nominal certain possible unstable% unstableExact% inexact% seconds")
for seed in range(options.seeds):
    names = np.random.default_rng(seed).choice(frame.columns, options.sensors, replace=False)
    columns = {name: frame[name].to_numpy(float) for name in names}
    for minSup in options.minSup:
        for shift in (0.25, 0.5, 1.0):                # ug/m3, the same for every boundary
            partition = Partition(TERMS, BOUNDS, [1.5] * 5, [shift] * 5, "ug/m3")
            start = time.perf_counter()
            patterns = mine(columns, {"pm": partition}, {n: "pm" for n in names}, minSup, maxLength=4)
            seconds = time.perf_counter() - start
            nominal = [p for p in patterns if p.nominal]
            certain = sum(p.certain for p in patterns)
            unstable = 100 * (1 - certain / max(len(nominal), 1))
            exact = [p for p in nominal if p.exact]   # their bounds are attained, so that instability is real
            unstableExact = 100 * np.mean([not p.certain for p in exact]) if exact else float("nan")
            inexact = 100 * np.mean([not p.exact for p in patterns])
            print(f"{seed:4} {minSup:6} {shift:5} {len(nominal):7} {certain:7} {len(patterns) - certain:8} "
                  f"{unstable:9.1f} {unstableExact:14.1f} {inexact:8.1f} {seconds:7.1f}", flush=True)
