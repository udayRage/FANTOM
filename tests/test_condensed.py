"""Top-k, closed and maximal patterns, and rules, compared with their definitions; and the helpers for real data."""

import io
import itertools
from email.message import Message

import numpy as np
import pytest

from fathom import FuzzyDatabase, Kind, MiningStopped, Neighbours, Partition, mine, mineCoverage, mineTopK
from fathom.__main__ import main
from fathom.data import datasets
from fathom.data.synthetic import randomDatabase

SEEDS = range(8)


def database(seed):
    return randomDatabase(30, 5, 0.6, True, decimals=1, seed=seed)             # few decimals, hence many ties


def supports(found):
    return {p.labels: p.support for p in found}


@pytest.mark.parametrize("seed", SEEDS)
def test_closed_and_maximal(seed):
    found = mine(database(seed), 0.05, maxPer=20)
    every = supports(found)
    larger = lambda a, same: any(set(a) < set(b) and (not same or every[a] == every[b]) for b in every)
    assert supports(found.closed()) == {a: s for a, s in every.items() if not larger(a, True)}
    assert supports(found.maximal()) == {a: s for a, s in every.items() if not larger(a, False)}
    closed = supports(found.closed())                # nothing is lost: the largest support of a closed superset
    assert every == {a: max(s for b, s in closed.items() if set(a) <= set(b)) for a in every}


@pytest.mark.parametrize("k, minLength", [(1, 1), (7, 1), (20, 2), (5, 3), (10**6, 1)])
def test_top_k_includes_ties(k, minLength):
    for seed in SEEDS:
        for constraints in ({}, {"maxPer": 15}, {"minAllConf": 0.2, "termsPerItem": 2}):
            data = database(seed)
            every = {a: s for a, s in supports(mine(data, 1e-9, **constraints)).items() if len(a) >= minLength}
            least = sorted(every.values(), reverse=True)[:k][-1] if every else 0
            assert supports(mineTopK(data, k, minLength=minLength, **constraints)) == {
                a: s for a, s in every.items() if s >= least}


def test_top_k_limits():
    data = database(0)
    assert len(mineTopK(FuzzyDatabase.fromRows([], []), 3)) == 0
    for wrong in (dict(k=0), dict(k=2.5), dict(k=3, minSup=1), dict(k=3, minLength=0)):
        with pytest.raises(ValueError):
            mineTopK(data, **wrong)
    with pytest.raises(MiningStopped):
        mineTopK(data, 10**6, maxPatterns=5)


def test_rules():
    data = database(1)
    found = mine(data, 0.05)
    s, rows = supports(found), len(data)
    expected = {(a, c): (s[p], s[p] / s[a], s[p] / s[a] * rows / s[c]) for p in s for n in range(1, len(p))
                for a in itertools.combinations(p, n) for c in [tuple(x for x in p if x not in a)] if s[p] >= 0.5 * s[a]}
    rules = found.rules(0.5)
    assert rules and {(r.antecedent, r.consequent): pytest.approx((r.support, r.confidence, r.lift)) for r in rules} == expected
    assert [r.confidence for r in rules] == sorted((r.confidence for r in rules), reverse=True)
    assert all(r.lift >= 1.2 for r in found.rules(0.5, minLift=1.2))
    with pytest.raises(ValueError, match="complete"):
        found.maximal().rules(0.1)
    with pytest.raises(ValueError):
        mineCoverage(data, 0.1, 0.1, 0.9).closed()


@pytest.mark.parametrize("maxLength", [1, 2, 3, 99])
def test_coverage_of_limited_length(maxLength):
    for seed in SEEDS:
        for thresholds in ((0.1, 0.3, 0.6), (0.05, 0.6, 0.9), (0.1, 0.8, 0.5)):
            every = supports(mineCoverage(database(seed), *thresholds))
            assert supports(mineCoverage(database(seed), *thresholds, maxLength=maxLength)) == {
                a: s for a, s in every.items() if len(a) <= maxLength}
    with pytest.raises(ValueError):
        mineCoverage(database(0), 0.1, 0.1, 0.5, maxLength=0)


def test_select():
    data = database(2)
    part = data.select(rows=slice(5, 20), items=["i1", "i3"])
    assert len(part) == 15 and set(part.itemNames) <= {"i1", "i3"} and part.start == data.stamps[5]
    whole = supports(mine(data, 1e-9))
    assert supports(mine(data.select(items=["i1", "i3"]), 1e-9)) == {
        a: s for a, s in whole.items() if {x.split(".")[0] for x in a} <= {"i1", "i3"}}
    assert len(data.select(rows=data.stamps > 1000)) == 0
    assert all(data.degreesOf(a).sum() == pytest.approx(s) for a, s in list(whole.items())[:50])
    for wrong in (dict(items=["nothing"]), dict(rows=[3, 2])):
        with pytest.raises(ValueError):
            data.select(**wrong)


def test_segments():
    data = FuzzyDatabase.fromRows([["a.High"], ["a.High", "b.Low"], ["a.High"], ["b.Low"]],
                                  [[0.5], [0.8, 1], [0.7], [0.4]], [1, 2, 4, 11])
    days = data.segments(3)                          # positions 1, 2 | 1 | - | 2: four segments, of which one is empty
    assert days.kind is Kind.segmented and len(days) == 4
    assert set(days.names) == {"(1,a).High", "(2,a).High", "(2,b).Low"}
    assert mine(days, 0.1)["(1,a).High", "(2,a).High"]["support"] == 0.5
    assert mine(days, 0.1)["(1,a).High"]["support"] == 1.2
    for length in (1, 2.0):
        with pytest.raises(ValueError):
            data.segments(length)
    with pytest.raises(ValueError):
        days.segments(2)


def test_neighbours_from_coordinates():
    # one degree of latitude is 111.195 km on a sphere with a radius of 6371.0088 km
    points = ["Point(10 0)", "Point(10 1)", "Point(10.0 2.0)", "Point(-179.5 0)", "Point(179.5 0)"]
    near = Neighbours.fromCoordinates(points, 111.2).relation
    assert near["Point(10 1)"] == {"Point(10 0)", "Point(10.0 2.0)"}
    assert near["Point(179.5 0)"] == {"Point(-179.5 0)"}                       # across the date line
    assert Neighbours.fromCoordinates(points, 111.1).relation["Point(10 1)"] == set()
    for items, distance in ((["a"], 5), (points, 0)):
        with pytest.raises(ValueError):
            Neighbours.fromCoordinates(items, distance)


@pytest.mark.parametrize("ranges", [True, False])
def test_datasets_are_read_only_as_far_as_needed(tmp_path, monkeypatch, ranges):
    monkeypatch.setenv("FATHOM_HOME", str(tmp_path))
    content = b"".join(b"%d\ta.Low\tb.High:0.5\t%s\n" % (i, b"0.25" * 1) for i in range(1, 9))
    asked = []

    class Reply(io.BytesIO):
        status, headers = 206 if ranges else 200, Message()

    def answer(request, timeout):
        first, last = map(int, request.get_header("Range").removeprefix("bytes=").split("-"))
        asked.append(first)
        reply = Reply(content[first:min(last, first + 49) + 1] if ranges else content)
        reply.headers["Content-Range"] = f"bytes {first}-{last}/{len(content)}"
        return reply
    monkeypatch.setattr(datasets.urllib.request, "urlopen", answer)
    Reply.headers = property(lambda self: self.__dict__.setdefault("h", Message()))
    assert datasets.fetch("rain", 3).read_bytes() == b"".join(content.splitlines(True)[:3])
    assert len(asked) == (2 if ranges else 1)
    assert len(datasets.load("rain", 3)) == 3 and len(asked) == (2 if ranges else 1)               # kept
    assert datasets.fetch("rain").read_bytes() == content
    for wrong in (lambda: datasets.fetch("nothing"), lambda: datasets.fetch("rain", 0), lambda: datasets.load("retail", 1)):
        with pytest.raises(ValueError):
            wrong()
    assert not list(tmp_path.rglob("*.tmp"))


def test_amounts_of_the_utility_layout(tmp_path, monkeypatch):
    monkeypatch.setenv("FATHOM_HOME", str(tmp_path))
    (tmp_path / "datasets").mkdir()
    (tmp_path / "datasets" / "supermarket.txt").write_text("TEA POT\tCUP:30:20\t10\nCUP:12:12\n")
    data = datasets.load("supermarket", partition=Partition(("Low", "High"), (15,), (5,)))
    assert supports(mine(data, 0.01)) == {("CUP.High",): 0.2, ("CUP.Low",): 1.8, ("TEA POT.High",): 1.0,
                                          ("CUP.Low", "TEA POT.High"): 1.0}


def test_command_line_top_k(tmp_path, capsys):
    path = tmp_path / "database.txt"
    database(3).save(path)
    assert main([str(path), "--top", "4", "--minLength", "2"]) == 0
    assert "support" in capsys.readouterr().out
    assert main([str(path), "--top", "4", "--minSup", "2"]) == 1


def test_the_agent_takes_a_distance(tmp_path):
    from fathom.agent import FathomAgent, Policy
    rng = np.random.default_rng(0)
    names = ["Point(139.7 35.6)", "Point(139.8 35.6)", "Point(135.5 34.7)"]
    rows = [[f"{n}.High" for n in names]] * 40
    data = FuzzyDatabase.fromRows(rows, rng.uniform(0.4, 1, (40, 3)).round(3).tolist())
    agent = FathomAgent(policy=Policy(autonomy="full", maxWorkers=1), folder=tmp_path)
    result = agent.run(data, parameters={"minSup": 0.1}, neighbours=20)
    assert result.state == "COMPLETED", result.reason
    assert result.specification["family"] == "georeferenced" and result.validation["certificate"] == "exact"
    assert {len(p) for p in result.patterns()} == {1, 2} and len(result.patterns()) == 4
