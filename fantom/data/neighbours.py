"""The neighbourhood relation between the items of a spatial database."""

import os
import re
from collections.abc import Iterable, Mapping
from typing import Literal

import numpy as np

_POINT = re.compile(r"\(\s*(-?\d+(?:\.\d+)?)[\s,]+(-?\d+(?:\.\d+)?)\s*\)")

type Asymmetric = Literal["error", "either", "mutual"]


class Neighbours:
    """A symmetric relation. ``asymmetric`` says what to do if only one of two items lists the other: raise an error,
    accept the pair (``"either"``) or ignore it (``"mutual"``)."""

    def __init__(self, relation: Mapping[str, Iterable[str]], asymmetric: Asymmetric = "error"):
        listed = {item: set(others) - {item} for item, others in relation.items()}
        oneWay = [(a, b) for a, others in listed.items() for b in others if a not in listed.get(b, ())]
        if asymmetric not in ("error", "either", "mutual"):
            raise ValueError(f"asymmetric={asymmetric!r} must be 'error', 'either' or 'mutual'")
        if oneWay and asymmetric == "error":
            a, b = oneWay[0]
            raise ValueError(f"{len(oneWay)} one-way pairs, such as {a} -> {b}; use asymmetric='either' or 'mutual'")
        for a, b in oneWay:
            if asymmetric == "either":
                listed.setdefault(b, set()).add(a)
            else:
                listed[a].discard(b)
        self.relation = listed

    @classmethod
    def fromCoordinates(cls, items: Iterable[str], maxDistance: float) -> "Neighbours":
        """Items named by a longitude and a latitude, ``Point(139.7 35.6)``, are neighbours if their distance on the globe
        is at most ``maxDistance`` kilometres. Pass ``database.itemNames``."""
        items = list(items)
        points = [_POINT.search(item) for item in items]
        if None in points:
            raise ValueError(f"{items[points.index(None)]!r} holds no point (longitude latitude)")
        if not maxDistance > 0:
            raise ValueError("maxDistance must be positive")
        lon, lat = np.radians(np.array([[float(p[1]), float(p[2])] for p in points]).reshape(-1, 2)).T
        relation = {}
        for i, item in enumerate(items):             # the haversine formula with the mean radius of the Earth
            h = np.sin((lat - lat[i]) / 2) ** 2 + np.cos(lat[i]) * np.cos(lat) * np.sin((lon - lon[i]) / 2) ** 2
            near = 2 * 6371.0088 * np.arcsin(np.sqrt(np.minimum(h, 1))) <= maxDistance
            relation[item] = [items[j] for j in np.flatnonzero(near).tolist() if j != i]
        return cls(relation)

    @classmethod
    def fromFile(cls, path: str | os.PathLike, sep: str = "\t", asymmetric: Asymmetric = "error") -> "Neighbours":
        """Every line holds an item and then its neighbours."""
        relation: dict[str, set[str]] = {}
        with open(path, encoding="utf-8") as lines:
            for line in lines:
                if parts := [x for x in map(str.strip, line.split(sep)) if x]:
                    relation.setdefault(parts[0], set()).update(parts[1:])
        return cls(relation, asymmetric)

    def bits(self, items: tuple[str, ...]) -> np.ndarray:
        """Bit j of row i says whether items i and j are neighbours."""
        index = {item: i for i, item in enumerate(items)}
        if items and not index.keys() & self.relation.keys():
            raise ValueError(f"no item of the database, such as {items[0]!r}, occurs in the neighbourhood")
        found = np.zeros((len(items), max(1, (len(items) + 63) // 64)), np.uint64)
        for item, others in self.relation.items():
            if (i := index.get(item)) is not None:
                for other in others:
                    if (j := index.get(other)) is not None:
                        found[i, j >> 6] |= np.uint64(1 << (j & 63))
        return found
