"""Input, fuzzification, parameter checks and output."""

import itertools
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

import fathom
from fathom import FuzzyDatabase, Kind, Neighbours, Partition
from fathom.data.database import splitLabel
from fathom.data.synthetic import randomDatabase
from fathom.fuzzify import CLASSIC, fuzzifyFile, fuzzifyTable


def write(tmp_path, text, name="db.txt"):
    path = tmp_path / name
    path.write_text(text)
    return path


@pytest.mark.parametrize("text, kind, rows", [
    ("a.L\tb.H:0.5\t1\n\n:\nb.H:0.2\n", "transactional", 3), ("5\ta.L:0.5\n2\ta.L\tb.L:1\t0.1\n", "temporal", 2),
    ("1\t2:a.L\ta.L:0.5\t1\n", "segmented", 1), (":\na.L:1\n", "transactional", 2), ("", "transactional", 0)])
def test_kinds_are_recognised_and_saved(text, kind, rows, tmp_path):
    db = FuzzyDatabase.fromFile(write(tmp_path, text))
    assert (db.kind, len(db)) == (kind, rows)
    db.save(tmp_path / "again.txt")
    again = FuzzyDatabase.fromFile(tmp_path / "again.txt")
    if rows:
        assert [list(p) for p in fathom.mine(again, 0.01)] == [list(p) for p in fathom.mine(db, 0.01)]


@pytest.mark.parametrize("text, message", [
    ("a.L\tb.L:1\t2\n", "line 1.*outside"), ("a.L 1\n", "labels:degrees"), ("a.L:1\nb.L\tc.L:1\n", "line 2: 2 labels"),
    ("1\ta.L:1\nx\ta.L:1\n", "line 2.*timestamp"), ("a.L:x\n", "line 1.*not a membership"), ("a.L:nan\n", "line 1")])
def test_bad_files(text, message, tmp_path):
    with pytest.raises(ValueError, match=message):
        FuzzyDatabase.fromFile(write(tmp_path, text))


def test_a_point_without_term_is_one_item():
    assert splitLabel("Point(139.7 35.6)") == ("Point(139.7 35.6)", "")
    assert splitLabel("Point(139.7 35.6).0-10") == ("Point(139.7 35.6)", "0-10")


def test_repeated_labels_keep_the_largest_degree_and_zeros_are_absent():
    db = FuzzyDatabase.fromRows([["a.L", "a.L", "b.L"]], [[.2, .7, 0]])
    assert fathom.mine(db, 0.1)["a.L"] == {"support": .7} and len(fathom.mine(db, 0.1)) == 1


@pytest.mark.parametrize("options", [
    dict(minSup=0), dict(minSup=0.0), dict(minSup=1.5), dict(minSup=True), dict(minSup="3"), dict(minSup=float("nan")),
    dict(minSup=1, maxPer=0), dict(minSup=1, maxPer=2.5), dict(minSup=1, maxIAT=3), dict(minSup=1, minPS=3),
    dict(minSup=1, minAllConf=0.0), dict(minSup=1, minAllConf=1.1), dict(minSup=1, termsPerItem=0),
    dict(minSup=1, maxLength=0), dict(minSup=1, workers=0), dict(minSup=1, timeout=0),
    dict(minSup=1, neighbours=Neighbours({"zz": []}))])
def test_invalid_parameters(options):
    with pytest.raises(ValueError):
        fathom.mine(randomDatabase(10, 3, temporal=True, seed=0), **options)


def test_parameters_that_the_database_does_not_support():
    plain = randomDatabase(20, 3, seed=0)
    with pytest.raises(ValueError, match="timestamps"):
        fathom.mine(plain, 1, maxPer=3)
    status = {p.name: p.status for p in fathom.parameters(plain)}
    assert status["minSup"] == "compulsory" and status["maxPer"] == status["maxIAT + minPS"] == "unavailable"
    status = {p.name: p.status for p in fathom.parameters(randomDatabase(20, 3, temporal=True, seed=0))}
    assert status["maxPer"] == status["maxIAT + minPS"] == status["termsPerItem"] == "optional"
    twice = FuzzyDatabase.fromRows([["a.L"]] * 2, [[1]] * 2, [4, 4])
    assert {p.name: p.status for p in fathom.parameters(twice)}["maxIAT + minPS"] == "unavailable"
    assert len(fathom.mine(twice, 1, maxPer=4)) == 1
    with pytest.raises(ValueError, match="distinct"):
        fathom.mine(twice, 1, maxIAT=2, minPS=1)


def test_limits():
    db = randomDatabase(2000, 14, 1.0, seed=0)
    with pytest.raises(fathom.MiningStopped, match="patterns"):
        fathom.mine(db, 1, maxPatterns=1000, workers=2)
    with pytest.raises(fathom.MiningStopped, match="longer"):
        fathom.mine(db, 1, timeout=0.05, workers=2)


def test_empty_results(tmp_path):
    db = randomDatabase(10, 3, seed=0)
    assert len(fathom.mine(db, 100)) == 0 and fathom.mine(db, 100).top(3) == []
    empty = FuzzyDatabase.fromFile(write(tmp_path, ""))
    assert len(fathom.mine(empty, 1)) == 0 and fathom.profile(empty).rows == 0 and fathom.parameters(empty)


def test_neighbours(tmp_path):
    with pytest.raises(ValueError, match="one-way"):
        Neighbours({"a": ["b"], "b": []})
    assert Neighbours({"a": ["b"]}, "either").relation == {"a": {"b"}, "b": {"a"}}
    assert Neighbours({"a": ["b"]}, "mutual").relation == {"a": set()}
    assert Neighbours.fromFile(write(tmp_path, "a\tb\nb\ta\t\nc\n")).relation == {"a": {"b"}, "b": {"a"}, "c": set()}
    names = tuple(f"n{i}" for i in range(130))       # more than one 64-bit word per row
    bits = Neighbours({"n3": ["n127"], "n127": ["n3"]}).bits(names)
    assert [(i, j) for i in range(130) for j in range(130) if int(bits[i, j >> 6]) >> (j & 63) & 1] == [(3, 127), (127, 3)]


def test_partitions(tmp_path):
    assert CLASSIC.degrees([0, 1, 3, 6, 8.5, 11, 40, np.nan]) == pytest.approx(np.array(
        [[0, 0, 0], [1, 0, 0], [.6, .4, 0], [0, 1, 0], [0, .5, .5], [0, 0, 1], [0, 0, 1], [0, 0, 0]]))
    region = write(tmp_path, "0\t2\tL\tL\n2\t6\tL\tM\n6\t10\tM\tH\n10\t100\tH\tH\n")
    assert Partition.fromRegionFile(region) == Partition(("L", "M", "H"), (4, 8), (2, 2), 0)
    crisp = Partition(("A", "B"), (5,), (0,))
    assert crisp.degrees([4.9, 5]).tolist() == [[1, 0], [0, 1]]
    for bad in ((("A",), (), ()), (("A", "B"), (1,), (-1,)), (("A", "B", "C"), (1, 2), (1, 1)), (("A.x", "B"), (1,), (0,))):
        with pytest.raises(ValueError):
            Partition(*bad)
    equal = Partition.fromQuantiles(np.arange(100.0)).degrees(np.arange(100.0))
    assert equal.sum(1) == pytest.approx(1) and equal.sum(0) == pytest.approx(100 / 3, rel=.05)


def test_fuzzification_of_every_layout(tmp_path):
    rows = {"transactional": "a\tb:3\t11\n", "temporal": "7\ta\tb:3\t11\n", "utility": "a\tb:14:3\t11\n"}
    for layout, text in rows.items():
        db = fuzzifyFile(write(tmp_path, text), CLASSIC, layout)
        assert {p.labels[0]: p.support for p in fathom.mine(db, 0.01, maxLength=1)} == {"a.L": .6, "a.M": .4, "b.H": 1}
    db = fuzzifyFile(write(tmp_path, "1\t2:a\ta:3\t11\n"), {"a": CLASSIC}, "segmented")
    assert db.kind is Kind.segmented and set(db.names) == {"(1,a).L", "(1,a).M", "(2,a).H"}
    table = pd.DataFrame({"x": [1, 6, np.nan], "y": [11, 0, 3]})
    db = fuzzifyTable(table, {"x": CLASSIC, "y": Partition(("Lo", "Hi"), (5,), (0,))}, stamps=[1, 2, 3])
    assert {p.labels[0]: p.support for p in fathom.mine(db, 0.1, maxLength=1)} == {"x.L": 1, "x.M": 1, "y.Hi": 1, "y.Lo": 2}
    with pytest.raises(ValueError, match="no partition"):
        fuzzifyTable(table, {"x": CLASSIC})


def test_output(tmp_path):
    db = randomDatabase(50, 4, temporal=True, seed=2)
    found = fathom.mine(db, 2, maxPer=60)
    frame = found.toDataFrame()
    assert len(frame) == len(found) == sum(found.lengths().values()) and list(frame) == ["pattern", "support", "periodicity"]
    found.save(tmp_path / "p.txt")
    assert len((tmp_path / "p.txt").read_text().splitlines()) == len(found)
    supports = [p.support for p in found.top(5, 2)]
    assert supports == sorted(supports, reverse=True) and all(len(p.labels) >= 2 for p in found.top(5, 2))


def test_command_line(tmp_path):
    randomDatabase(50, 4, temporal=True, seed=2).save(tmp_path / "db.txt")
    run = lambda *a: subprocess.run([sys.executable, "-m", "fathom", str(tmp_path / "db.txt"), *a], capture_output=True,
                                    text=True)
    assert "compulsory" in run().stdout
    assert run("--minSup", "2", "--maxPer", "60", "--output", str(tmp_path / "o.txt")).returncode == 0
    assert (tmp_path / "o.txt").exists() and "error:" in run("--minSup", "0").stderr
