"""Transfer of partitions from earlier attributes to a new one: a transparent baseline, not a trained model.

An attribute is described by its unit and by quantiles of its values. For the same unit the boundaries keep their
physical meaning and are copied; otherwise they are mapped through the quantiles. If no earlier attribute is close
enough, nothing is transferred, which protects against negative transfer.
"""

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from fantom.partition import Partition

LEVELS = np.linspace(0, 1, 21)


@dataclass(frozen=True)
class Profile:
    """All that is known about an attribute outside the mining step: no rows, but quantiles include the extremes."""

    name: str
    unit: str
    count: int
    missing: float
    quantiles: tuple

    @classmethod
    def of(cls, name, values, unit=""):
        values = np.asarray(values, float)
        known = values[np.isfinite(values)]
        if not len(known):
            raise ValueError(f"{name} has no values")
        return cls(name, unit, len(known), 1 - len(known) / len(values), tuple(np.quantile(known, LEVELS).tolist()))


def distance(a, b):
    """The mean difference of the inner quantiles, in interquartile ranges; location and scale count for one unit."""
    x, y = np.array(a.quantiles)[1:-1], np.array(b.quantiles)[1:-1]
    spread = lambda q: (q[14] - q[4]) or (q[-1] - q[0]) or 1.0
    if a.unit and a.unit == b.unit:
        return float(np.abs(x - y).mean() / max(spread(x), spread(y)))
    return float(np.abs((x - x[9]) / spread(x) - (y - y[9]) / spread(y)).mean())


class Knowledge:
    """Partitions that a user accepted, with the profiles of their attributes."""

    def __init__(self, path=None):
        self.path = Path(path) if path else None
        self.entries = []
        if self.path and self.path.exists():
            for entry in json.loads(self.path.read_text(encoding="utf-8")):
                profile = {**entry["profile"], "quantiles": tuple(entry["profile"]["quantiles"])}
                self.entries.append((Profile(**profile), Partition(**entry["partition"])))

    def add(self, profile, partition):
        if (profile, partition) in self.entries:
            return
        self.entries.append((profile, partition))
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            data = [{"profile": asdict(p), "partition": asdict(q)} for p, q in self.entries]
            self.path.write_text(json.dumps(data, indent=1), encoding="utf-8")

    def transfer(self, profile, maxDistance=0.5):
        """(partition, source profile, distance), or None if no source is close enough."""
        ranked = sorted(((distance(profile, p), i) for i, (p, _) in enumerate(self.entries)))
        for gap, index in ranked:
            if gap > maxDistance:
                break
            source, partition = self.entries[index]
            label = f"transfer from {source.name}"
            if profile.unit and profile.unit == source.unit:
                return Partition(partition.terms, partition.bounds, partition.widths, partition.tolerances,
                                 profile.unit, label), source, gap
            move = lambda x: float(np.interp(np.interp(x, source.quantiles, LEVELS), LEVELS, profile.quantiles))
            bounds = [move(b) for b in partition.bounds]
            if all(a < b for a, b in zip(bounds, bounds[1:])):
                return Partition.around(partition.terms, bounds, unit=profile.unit, source=label), source, gap
        return None
