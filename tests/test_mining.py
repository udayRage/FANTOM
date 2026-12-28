"""The compiled searches against the enumerated definitions."""

import itertools
import random
from fractions import Fraction

import pytest
from reference import coverage, itemsets, read

import fathom
from fathom.baselines import twoPhase
from fathom.patterns import (correlated, frequent, georeferenced, georeferencedPeriodic, partiallyPeriodic, periodic,
                             segmentPeriodic)


def database(seed, rows=30, items=5, decimals=1):
    """The text of a random temporal database with ties, repeated supports and empty intersections."""
    rng, time, lines = random.Random(seed), 0, []
    for _ in range(rows):
        time += rng.choice([1, 1, 2, 5])
        labels, degrees = [], []
        for i in rng.sample(range(items), rng.randint(1, items)):
            low = round(rng.random(), decimals)
            for term, degree in (("L", low), ("M", round(1 - low, decimals)), ("H", 1.0 if rng.random() < .2 else 0)):
                if degree or rng.random() < .1:
                    labels.append(f"i{i}.{term}")
                    degrees.append(str(degree))
        lines.append("\t".join([str(time), *labels]) + ":" + "\t".join(degrees))
    rng.shuffle(lines)                               # the rows need not be in time order
    return "\n".join(lines)


def load(text, tmp_path, name="db.txt"):
    path = tmp_path / name
    path.write_text(text)
    rows, stamps = read(text)
    if stamps:
        order = sorted(range(len(rows)), key=stamps.__getitem__)
        rows, stamps = [rows[i] for i in order], [stamps[i] for i in order]
    return fathom.FuzzyDatabase.fromFile(path), rows, stamps


def same(found, expected):
    patterns = list(found)
    assert len(patterns) == len({p.labels for p in patterns})
    assert {p.labels for p in patterns} == set(expected)
    for labels, measures in patterns:
        assert measures == pytest.approx({k: float(v) for k, v in expected[labels].items()}, rel=1e-12)


NEAR = {"i0": {"i1", "i2", "i3"}, "i1": {"i0", "i2"}, "i2": {"i0", "i1", "i4"}, "i3": {"i0"}, "i4": {"i2"}}
CONSTRAINTS = {"minAllConf": dict(minAllConf=0.3), "maxPer": dict(maxPer=25), "partial": dict(maxIAT=3, minPS=4),
               "near": dict(near=NEAR), "maxLength": dict(maxLength=2)}
COMBINATIONS = [c for n in range(len(CONSTRAINTS) + 1) for c in itertools.combinations(CONSTRAINTS, n)]


@pytest.mark.parametrize("names", COMBINATIONS, ids="+".join)
def test_every_combination_of_constraints(names, tmp_path):
    options = {k: v for name in names for k, v in CONSTRAINTS[name].items()}
    exact = {k: Fraction(str(v)) if isinstance(v, float) else v for k, v in options.items()}
    ours = dict(options)
    if "near" in ours:
        ours["neighbours"] = fathom.Neighbours(ours.pop("near"))
    for seed in range(3):
        db, rows, stamps = load(database(seed), tmp_path)
        for minSup in (1, 3, 0.1):
            least = minSup if isinstance(minSup, int) else Fraction(str(minSup)) * len(rows)
            same(fathom.mine(db, minSup, **ours), itemsets(rows, stamps, least, **exact))


@pytest.mark.parametrize("seed", range(5))
def test_sparse_databases_take_the_other_join_paths(seed, tmp_path):
    db, rows, stamps = load(database(seed + 50, rows=120, items=7, decimals=2), tmp_path)
    rng = random.Random(seed)                        # rare labels among common ones: galloping and row-wise joins
    text = "\n".join("\t".join([str(t), *row]) + ":" + "\t".join(str(float(d)) for d in row.values())
                     for t, row in zip(stamps, ({k: v for k, v in r.items() if k[:2] in ("i0", "i1") or
                                                 rng.random() < .04 * int(k[1])} for r in rows)) if row)
    db, rows, stamps = load(text, tmp_path)
    for options in ({}, dict(maxPer=200), dict(maxIAT=10, minPS=1)):
        same(fathom.mine(db, 1, **options), itemsets(rows, stamps, 1, **options))


@pytest.mark.parametrize("seed", range(6))
def test_coverage(seed, tmp_path):
    text = database(seed, rows=20, items=3)
    db, rows = load(text, tmp_path)[0], read(text)[0]
    for thresholds in ((.1, .3, .5), (.05, .6, .3), (.2, .1, 1.0)):
        same(fathom.mineCoverage(db, *thresholds), coverage(rows, *(Fraction(str(x)) for x in thresholds)))


def test_a_support_equal_to_the_threshold_is_kept():
    db = fathom.FuzzyDatabase.fromRows([["a.L"]] * 3, [[0.1], [0.2], [0.3]])
    assert len(fathom.mine(db, 0.2)) == 1            # 0.1 + 0.2 + 0.3 = 0.2 * 3, not so in floating point
    db = fathom.FuzzyDatabase.fromRows([["a.L"]] * 7 + [["b.L"]] * 93, [[1]] * 100)
    assert len(fathom.mine(db, 0.07)) == 2           # 0.07 * 100 is 7.000000000000001 in floating point


@pytest.mark.parametrize("workers", [1, 2, 4])
def test_threads_change_nothing(workers, tmp_path):
    db, _, _ = load(database(1, rows=200, items=8), tmp_path)
    assert list(fathom.mine(db, 5, workers=workers)) == list(fathom.mine(db, 5, workers=1))


def test_terms_per_item_keeps_the_strongest(tmp_path):
    db, rows, stamps = load(database(4, decimals=3), tmp_path)
    support = {x: sum(r.get(x, 0) for r in rows) for r0 in rows for x in r0}
    best = {}
    for label, value in support.items():
        best.setdefault(label[:2], []).append((-value, label))
    kept = {min(options)[1] for options in best.values()}
    assert all(len({v for v, _ in options}) == len(options) for options in best.values())      # no ties
    reduced = [{k: v for k, v in row.items() if k in kept} for row in rows]
    same(fathom.mine(db, 2, termsPerItem=1), itemsets(reduced, stamps, 2))


def test_segments(tmp_path):
    path = tmp_path / "s.txt"
    path.write_text("1\t1\t2:a.L\tb.H\ta.L:0.5\t1\t0.4\n1\t2:a.L\ta.L:0.7\t0.6\n2\t1:b.H\tb.H:0.3\t1\n")
    found = segmentPeriodic(fathom.FuzzyDatabase.fromFile(path), 0.3)
    assert found["(1,a).L", "(2,a).L"] == {"support": 1.0}
    assert found["(1,b).H"] == {"support": 2.0}


def test_family_functions_equal_the_general_search(tmp_path):
    db, _, _ = load(database(2), tmp_path)
    near = fathom.Neighbours(NEAR)
    for found, options in ((frequent(db, 2), {}), (correlated(db, 2, .4), dict(minAllConf=.4)),
                           (periodic(db, 2, 30), dict(maxPer=30)),
                           (partiallyPeriodic(db, 2, 4, 3), dict(maxIAT=4, minPS=3)),
                           (georeferenced(db, near, 2), dict(neighbours=near)),
                           (georeferencedPeriodic(db, near, 2, 30), dict(neighbours=near, maxPer=30))):
        assert list(found) == list(fathom.mine(db, 2, **options)) and len(found)
    assert twoPhase(db, 2, 4, 3) == dict(partiallyPeriodic(db, 2, 4, 3))
    with pytest.raises(ValueError, match="segmented"):
        segmentPeriodic(db, 2)
