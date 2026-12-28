"""From quantities to a fuzzy database.

``partitions`` is one :class:`Partition` for all items, or a mapping from every item to its own.
"""

import itertools
import os
from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Literal

import numpy as np

from fathom.data.database import FuzzyDatabase, Kind
from fathom.engine.fixedPoint import UNIT
from fathom.fuzzify.partition import Partition

type Partitions = Partition | Mapping[str, Partition]
type Layout = Literal["transactional", "temporal", "utility", "segmented"]


def fuzzify(items: Sequence[str], itemIds, rowIds, values, rows: int, partitions: Partitions, stamps=None,
            kind: Kind | None = None, start: int = 0) -> FuzzyDatabase:
    """Entry e says that item ``items[itemIds[e]]`` has the quantity ``values[e]`` in row ``rowIds[e]``."""
    itemIds, rowIds, values = np.asarray(itemIds, np.int64), np.asarray(rowIds, np.int64), np.asarray(values, float)
    if isinstance(partitions, Partition):
        groups = {partitions: range(len(items))}
    else:
        if missing := [item for item in items if _series(item) not in partitions]:
            raise ValueError(f"{len(missing)} items have no partition, such as {missing[0]!r}")
        groups = defaultdict(list)
        for i, item in enumerate(items):
            groups[partitions[_series(item)]].append(i)
    names, parts = [], []
    for partition, members in groups.items():
        first = np.full(len(items), -1)
        first[list(members)] = len(names) + np.arange(len(members)) * len(partition.terms)
        names += [f"{items[i]}.{term}" for i in members for term in partition.terms]
        chosen = np.flatnonzero(first[itemIds] >= 0)
        units = np.rint(partition.degrees(values[chosen]) * UNIT).astype(np.int32)
        at, term = np.nonzero(units)
        parts.append((rowIds[chosen[at]], chosen[at], first[itemIds[chosen[at]]] + term, units[at, term]))
    row, entry, label, unit = (np.concatenate(x) for x in zip(*parts)) if parts else [np.empty(0, np.int64)] * 4
    order = np.lexsort((label, entry, row))
    used, labels = np.unique(label[order], return_inverse=True)
    ends = np.r_[0, np.cumsum(np.bincount(row, minlength=rows))]
    if kind is None:
        kind = Kind.transactional if stamps is None else Kind.temporal
    return FuzzyDatabase(kind, tuple(names[x] for x in used), ends, labels, unit[order], stamps, start)


def _series(item: str) -> str:
    """The item without its position in the segment: ``(1,a)`` -> ``a``."""
    return item[1:-1].split(",", 1)[1] if item.startswith("(") and "," in item and item.endswith(")") else item


def fuzzifyTable(table: Mapping[str, Sequence[float]], partitions: Partitions, stamps=None,
                 start: int = 0) -> FuzzyDatabase:
    """A wide table, such as a pandas data frame of numbers: one column per item and one row per time or transaction."""
    items = [str(name) for name in table.keys()]
    if not items:
        raise ValueError("the table has no columns")
    matrix = np.column_stack([np.asarray(table[name], float) for name in table.keys()])
    row, item = np.nonzero(np.isfinite(matrix))
    return fuzzify(items, item, row, matrix[row, item], len(matrix), partitions, stamps, start=start)


def fuzzifyFile(path: str | os.PathLike, partitions: Partitions, layout: Layout = "transactional", sep: str = "\t",
                start: int = 0) -> FuzzyDatabase:
    """A file with one quantity per item. The layouts are ``items:quantities``, the same with a leading timestamp,
    ``items:total:utilities`` and ``times:items:quantities``."""
    if layout not in ("transactional", "temporal", "utility", "segmented"):
        raise ValueError(f"unknown layout {layout!r}")
    ids = defaultdict(itertools.count().__next__)
    itemIds, rowIds, values, stamps, rows = [], [], [], [], 0
    with open(path, encoding="utf-8") as lines:
        for number, line in enumerate(lines, 1):
            if not line.strip():
                continue
            fields = [[x for x in map(str.strip, part.split(sep)) if x] for part in line.split(":")]
            match layout, fields:
                case "transactional", [names, numbers]:
                    pass
                case "temporal", [[stamp, *names], numbers]:
                    stamps.append(int(stamp))
                case "utility", [names, _, numbers]:
                    pass
                case "segmented", [times, names, numbers] if len(times) == len(names):
                    names = [f"({t},{name})" for t, name in zip(times, names)]
                case _:
                    raise ValueError(f"line {number} does not have the layout {layout}")
            if len(names) != len(numbers):
                raise ValueError(f"line {number}: {len(names)} items but {len(numbers)} quantities")
            itemIds += [ids[name] for name in names]
            rowIds += [rows] * len(names)
            values += map(float, numbers)
            rows += 1
    return fuzzify(list(ids), itemIds, rowIds, values, rows, partitions, stamps if layout == "temporal" else None,
                   Kind.segmented if layout == "segmented" else None, start)
