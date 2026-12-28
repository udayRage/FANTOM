"""The fuzzy database: one compact representation for all kinds of fuzzy data.

======================  =====================================  ==================================
kind                    a row is                               one line of a file
======================  =====================================  ==================================
transactional           a transaction                          ``a.Low  b.High:0.8  0.3``
temporal                a transaction with a timestamp         ``5  a.Low  b.High:0.8  0.3``
segmented               a segment (such as a day) of a         ``1  2:a.Low  b.High:0.8  0.3``
                        multiple time series
======================  =====================================  ==================================

A *label* is a fuzzy item ``item.term``; the term follows the last full stop. In a segmented database the item includes
its position in the segment, ``(1,a)``, so that one series can occur several times in a pattern.
"""

import itertools
import os
from array import array
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from enum import StrEnum

import numpy as np

from atfpm.engine import kernels
from atfpm.engine.fixedPoint import UNIT, degreeToUnits


class Kind(StrEnum):
    """What a row of a database is; see the table above."""

    transactional = "transactional"
    temporal = "temporal"
    segmented = "segmented"


class _Degrees(dict):
    """Text -> units; a database has few distinct degrees, so that each is parsed once."""

    def __missing__(self, text):
        units = self[text] = degreeToUnits(text)
        return units


def splitLabel(label: str) -> tuple[str, str]:
    """(item, term). A full stop inside parentheses, as in ``Point(139.7 35.6)``, separates no term."""
    item, stop, term = label.rpartition(".")
    return (item, term) if stop and item and ")" not in term else (label, "")


@dataclass(frozen=True, slots=True, eq=False)
class FuzzyDatabase:
    """Rows in compressed form: row r holds ``labels[indptr[r]:indptr[r + 1]]`` with their ``degrees`` in units.

    Use :meth:`fromFile`, :meth:`fromRows`, :meth:`fromDataFrame` or :mod:`atfpm.fuzzify` to create one. ``start`` is
    the time from which the first period of a pattern is measured.
    """

    kind: Kind
    names: tuple[str, ...]
    indptr: np.ndarray
    labels: np.ndarray
    degrees: np.ndarray
    stamps: np.ndarray | None = None
    start: int = 0
    itemNames: tuple[str, ...] = field(init=False)
    itemOf: np.ndarray = field(init=False)

    def __post_init__(self):
        put = lambda name, value: object.__setattr__(self, name, value)
        put("kind", Kind(self.kind))
        if (self.stamps is not None) != (self.kind is Kind.temporal):
            raise ValueError("a temporal database, and no other, needs timestamps")
        indptr, labels = np.asarray(self.indptr, np.int64), np.asarray(self.labels, np.int32)
        degrees = np.asarray(self.degrees, np.int32)
        order = np.arange(len(indptr) - 1)
        if self.stamps is not None:
            stamps = np.asarray(self.stamps, np.int64)
            if len(stamps) != len(order):
                raise ValueError("every row needs one timestamp")
            order = np.argsort(stamps, kind="stable")
            put("stamps", stamps[order])
            if len(stamps) and self.stamps[0] < self.start:
                raise ValueError(f"the timestamp {self.stamps[0]} lies before start={self.start}")
        # sorted by time, without degrees of 0, and with the largest degree of a repeated label
        for name, value in zip(("indptr", "labels", "degrees"),
                               kernels.canonical(indptr, labels, degrees, order, len(self.names))):
            put(name, value)
        ids = defaultdict(itertools.count().__next__)
        put("itemOf", np.fromiter((ids[splitLabel(name)[0]] for name in self.names), np.int32, len(self.names)))
        put("itemNames", tuple(ids))

    def __len__(self) -> int:
        return len(self.indptr) - 1

    def __repr__(self) -> str:
        return (f"FuzzyDatabase({self.kind}, {len(self):,} rows, {len(self.itemNames):,} items, "
                f"{len(self.names):,} labels, {len(self.labels):,} entries)")

    @classmethod
    def fromFile(cls, path: str | os.PathLike, sep: str = "\t", start: int = 0) -> "FuzzyDatabase":
        """Read a file; its kind is recognised from the first row that has entries. Blank lines are skipped."""
        if not sep:
            raise ValueError("sep must not be empty")
        with open(path, encoding="utf-8") as lines:
            return cls._parse(lines, sep, start)

    @classmethod
    def _parse(cls, lines: Iterable[str], sep: str, start: int) -> "FuzzyDatabase":
        ids = defaultdict(itertools.count().__next__)
        known = _Degrees()
        labels, degrees, ends, stamps = array("i"), array("i"), array("q", [0]), array("q")
        kind, waiting = None, 0
        for number, line in enumerate(lines, 1):
            if not line.strip():
                continue
            left, colon, right = line.rstrip("\r\n").rpartition(":")
            if not colon:
                raise ValueError(f"line {number}: expected labels:degrees")
            values = [x for x in map(str.strip, right.split(sep)) if x]
            if kind is None:
                if not values and not left.strip():
                    waiting += 1                                    # an empty row before the kind is known
                    continue
                kind = cls._recognise(left, values, sep, number)
                if waiting and kind is Kind.temporal:
                    raise ValueError("a row without a timestamp in a temporal database")
                ends.extend([0] * waiting)
            if kind is Kind.segmented:
                times, _, names = left.partition(":")
                times = [x for x in map(str.strip, times.split(sep)) if x]
                names = [x for x in map(str.strip, names.split(sep)) if x]
                if len(times) != len(names):
                    raise ValueError(f"line {number}: {len(times)} times for {len(names)} labels")
                names = [_timed(t, name) for t, name in zip(times, names)]
            else:
                names = [x for x in map(str.strip, left.split(sep)) if x]
                if kind is Kind.temporal:
                    try:
                        stamps.append(int(names.pop(0)))
                    except (IndexError, ValueError) as error:
                        raise ValueError(f"line {number}: the row must start with an integer timestamp") from error
            if len(names) != len(values):
                raise ValueError(f"line {number}: {len(names)} labels but {len(values)} degrees")
            labels.extend(map(ids.__getitem__, names))
            try:
                degrees.extend(map(known.__getitem__, values))
            except ValueError as error:
                raise ValueError(f"line {number}: {error}") from error
            ends.append(len(labels))
        return cls(kind or Kind.transactional, tuple(ids), np.frombuffer(ends, np.int64),
                   np.frombuffer(labels, np.int32), np.frombuffer(degrees, np.int32),
                   np.frombuffer(stamps, np.int64) if kind is Kind.temporal else None, start)

    @staticmethod
    def _recognise(left, values, sep, number) -> Kind:
        entries = lambda text: sum(bool(x.strip()) for x in text.split(sep))
        times, colon, names = left.partition(":")
        if colon and entries(times) == entries(names) == len(values):       # first, as "1  2:a  b" has three parts
            return Kind.segmented
        count = entries(left)
        if count == len(values):
            return Kind.transactional
        if count == len(values) + 1:
            return Kind.temporal
        raise ValueError(f"line {number}: {count} labels but {len(values)} degrees")

    @classmethod
    def fromRows(cls, rows: Iterable[Sequence[str]], degrees: Iterable[Sequence[float]],
                 stamps: Sequence[int] | None = None, start: int = 0) -> "FuzzyDatabase":
        """A database from Python lists: the labels of every row, their degrees, and timestamps for a temporal
        database."""
        ids = defaultdict(itertools.count().__next__)
        flat, values, ends = array("i"), array("i"), array("q", [0])
        for row, (names, numbers) in enumerate(zip(rows, degrees, strict=True), 1):
            if len(names) != len(numbers):
                raise ValueError(f"row {row}: {len(names)} labels but {len(numbers)} degrees")
            flat.extend(ids[str(name)] for name in names)
            values.extend(map(degreeToUnits, numbers))
            ends.append(len(flat))
        return cls(Kind.transactional if stamps is None else Kind.temporal, tuple(ids), np.frombuffer(ends, np.int64),
                   np.frombuffer(flat, np.int32), np.frombuffer(values, np.int32),
                   None if stamps is None else np.asarray(stamps), start)

    @classmethod
    def fromDataFrame(cls, frame, start: int = 0) -> "FuzzyDatabase":
        """PAMI's data frames: columns ``Transactions`` and ``fuzzyValues``, and ``TS`` for a temporal database."""
        missing = {"Transactions", "fuzzyValues"} - set(frame.columns)
        if missing:
            raise ValueError(f"the data frame lacks the columns {sorted(missing)}")
        return cls.fromRows(frame["Transactions"], frame["fuzzyValues"],
                            frame["TS"].to_numpy() if "TS" in frame.columns else None, start)

    def save(self, path: str | os.PathLike, sep: str = "\t") -> None:
        """Write a text file that :meth:`fromFile` reads."""
        shown = {}
        with open(path, "w", encoding="utf-8") as out:
            for row in range(len(self)):
                part = slice(self.indptr[row], self.indptr[row + 1])
                names = [self.names[x] for x in self.labels[part]]
                text = [shown.setdefault(x, f"{x / UNIT:.9f}".rstrip("0").rstrip("."))
                        for x in self.degrees[part].tolist()]
                match self.kind:
                    case Kind.temporal:
                        left = sep.join([str(self.stamps[row]), *names])
                    case Kind.segmented:
                        pairs = [name[1:].split(",", 1) for name in names]
                        left = sep.join(t for t, _ in pairs) + ":" + sep.join(_untimed(rest) for _, rest in pairs)
                    case _:
                        left = sep.join(names)
                out.write(f"{left}:{sep.join(text)}\n")

    def select(self, rows=None, items=None) -> "FuzzyDatabase":
        """A part of the database: ``rows`` is a slice, a mask or an index array in ascending order, and ``items`` names the
        items to keep. Rows without a remaining label stay, so that proportions keep their meaning."""
        chosen = np.arange(len(self))[slice(None) if rows is None else rows]
        if len(chosen) > 1 and (np.diff(chosen) <= 0).any():
            raise ValueError("the rows must be in ascending order")
        wanted = np.ones(len(self.names), bool)
        if items is not None:
            items = set(items)
            if missing := items - set(self.itemNames):
                raise ValueError(f"{len(missing)} items are not in the database, such as {min(missing)!r}")
            wanted = np.array([name in items for name in self.itemNames], bool)[self.itemOf]
        mask = np.zeros(len(self), bool)
        mask[chosen] = True
        keep = np.repeat(mask, np.diff(self.indptr)) & wanted[self.labels]
        used, labels = np.unique(self.labels[keep], return_inverse=True)
        ends = np.r_[0, np.cumsum(keep)][self.indptr]
        lengths = np.diff(ends)[chosen]
        stamps = None if self.stamps is None else self.stamps[chosen]
        return FuzzyDatabase(self.kind, tuple(self.names[x] for x in used), np.r_[0, np.cumsum(lengths)], labels,
                             self.degrees[keep], stamps, self.start if stamps is None or rows is None or not len(stamps)
                             else int(stamps[0]))

    def degreesOf(self, labels: str | Iterable[str]) -> np.ndarray:
        """The degree of a pattern in every row: the smallest degree of its labels there. Its sum is the support."""
        found = np.full(len(self), UNIT, np.int64)
        for label in [labels] if isinstance(labels, str) else labels:
            if label not in self.names:
                raise ValueError(f"{label!r} is not in the database")
            at = np.flatnonzero(self.labels == self.names.index(label))
            column = np.zeros(len(self), np.int64)
            column[np.searchsorted(self.indptr, at, side="right") - 1] = self.degrees[at]
            np.minimum(found, column, out=found)
        return found / UNIT

    def segments(self, length: int, origin: int = 1) -> "FuzzyDatabase":
        """Cut a temporal database into segments of ``length`` time units, such as days of 24 hours. The label ``a.High``
        at the p-th position of a segment becomes ``(p,a).High``. ``origin`` is the first timestamp of a segment.
        Segments without data between the first and the last one count as rows."""
        if self.kind is not Kind.temporal:
            raise ValueError(f"segments need timestamps, but the database is {self.kind}")
        if not isinstance(length, int) or length < 2:
            raise ValueError("length must be an int of at least 2")
        if (np.diff(self.stamps) == 0).any():
            raise ValueError("segments need distinct timestamps")
        if not len(self):
            return FuzzyDatabase(Kind.segmented, (), self.indptr, self.labels, self.degrees)
        part, position = np.divmod(self.stamps - origin, length)
        rowOf = np.repeat(np.arange(len(self)), np.diff(self.indptr))
        key, labels = np.unique(position[rowOf] * len(self.names) + self.labels, return_inverse=True)
        names = []
        for value in key.tolist():
            at, label = divmod(value, len(self.names))
            item, term = splitLabel(self.names[label])
            names.append(f"({at + 1},{item})" + (f".{term}" if term else ""))
        ends = np.r_[0, np.cumsum(np.bincount((part - part[0])[rowOf], minlength=int(part[-1] - part[0]) + 1))]
        return FuzzyDatabase(Kind.segmented, tuple(names), ends, labels, self.degrees)

    def saveBinary(self, path: str | os.PathLike) -> None:
        """A NumPy file that :meth:`fromBinary` reads much faster than text."""
        stamps = {} if self.stamps is None else {"stamps": self.stamps}
        with open(path, "wb") as out:
            np.savez(out, kind=str(self.kind), names=np.array(self.names, dtype=str), indptr=self.indptr,
                     labels=self.labels, degrees=self.degrees, start=self.start, **stamps)

    @classmethod
    def fromBinary(cls, path: str | os.PathLike) -> "FuzzyDatabase":
        """Read a file of :meth:`saveBinary`."""
        with np.load(path, allow_pickle=False) as data:
            return cls(Kind(str(data["kind"])), tuple(data["names"].tolist()), data["indptr"], data["labels"],
                       data["degrees"], data["stamps"] if "stamps" in data else None, int(data["start"]))


def _timed(time: str, label: str) -> str:
    item, term = splitLabel(label)
    return f"({time},{item}).{term}" if term else f"({time},{item})"


def _untimed(rest: str) -> str:
    item, _, term = rest.rpartition(")")
    return item + term
