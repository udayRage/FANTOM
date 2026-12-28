import itertools

import numpy as np
import pytest

from fantom import Fantom, Knowledge, Partition, PartitionAgent, Profile, mine
from fantom.miner import witnesses

TERMS = ("Low", "Medium", "High")
PART = Partition(TERMS, (10, 20), (2, 3), (1, 1.5))


def data(seed, rows=40, attributes=4):
    rng = np.random.default_rng(seed)
    values = rng.uniform(0, 30, (attributes, rows))
    values[rng.random(values.shape) < 0.1] = np.nan
    return {f"a{i}": v for i, v in enumerate(values)}


def membership(v, term, bounds, widths):
    """Scalar definition, independent of the package."""
    if v != v:
        return 0.0
    rise = [min(1.0, max(0.0, (v - b + w) / (2 * w))) for b, w in zip(bounds, widths)]
    return {"Low": 1 - rise[0], "Medium": rise[0] - rise[1], "High": rise[1]}[term]


def support(columns, items, bounds):
    rows = len(next(iter(columns.values())))
    return sum(min(membership(columns[a][r], t, bounds[a], PART.widths) for a, t in items) for r in range(rows))


def allPatterns(columns):
    for n in range(1, len(columns) + 1):
        for names in itertools.combinations(sorted(columns), n):
            for terms in itertools.product(TERMS, repeat=n):
                yield tuple(zip(names, terms))


@pytest.mark.parametrize("seed", range(4))
def test_own_partitions_complete_and_bounds_attained(seed):
    columns = data(seed, attributes=3)
    partitions = {a: PART for a in columns}
    found = {p.items: p for p in mine(columns, partitions, {a: a for a in columns}, 4)}
    corners = [(10 + x, 20 + y) for x in (-1, 0, 1) for y in (-1.5, 0, 1.5)]
    for items in allPatterns(columns):
        names = [a for a, _ in items]
        values = [support(columns, items, dict(zip(names, c))) for c in itertools.product(corners, repeat=len(names))]
        if max(values) >= 4:
            p = found.pop(items)
            assert p.exact
            assert (p.low, p.high) == pytest.approx((min(values), max(values)))
            assert p.support == pytest.approx(support(columns, items, {a: (10, 20) for a in names}))
            assert p.certain == (min(values) >= 4)
    assert not found


@pytest.mark.parametrize("seed", range(4))
def test_shared_partition_bounds_hold_and_exact_ones_are_attained(seed):
    columns = data(seed)
    assignment = {a: "shared" for a in columns}
    patterns = mine(columns, {"shared": PART}, assignment, 3)
    grid = [(10 + x, 20 + y) for x in np.linspace(-1, 1, 5) for y in np.linspace(-1.5, 1.5, 5)]
    assert {p.exact for p in patterns} == {True, False}
    for p in patterns:
        values = [support(columns, p.items, {a: b for a in columns}) for b in grid]
        assert p.low <= min(values) + 1e-9 and max(values) <= p.high + 1e-9
        if p.exact:
            assert (p.low, p.high) == pytest.approx((min(values), max(values)))
        terms = [TERMS.index(t) for _, t in p.items]
        assert p.exact == (not any(abs(i - j) == 1 for i in terms for j in terms))
    found = {p.items for p in patterns}
    for items in allPatterns(columns):
        if max(support(columns, items, {a: b for a in columns}) for b in grid[::6]) >= 3:
            assert items in found


def test_shared_adjacent_terms_can_have_a_loose_bound():
    columns = {"x": np.array([10.0]), "y": np.array([10.0])}
    part = Partition(("Low", "High"), (10,), (2,), (1,))
    p, = [p for p in mine(columns, {"s": part}, {"x": "s", "y": "s"}, 0.01) if len(p.items) == 2
          and p.items == (("x", "Low"), ("y", "High"))]
    assert not p.exact and witnesses(p.items, {"s": part}, {"x": "s", "y": "s"}) is None
    assert p.high == pytest.approx(0.75)             # but min(m, 1 - m) never exceeds 0.5


def test_no_tolerance_gives_one_support():
    columns = data(1)
    part = Partition(TERMS, (10, 20), (2, 3), (0, 0))
    for p in mine(columns, {"s": part}, {a: "s" for a in columns}, 0.1):
        assert p.low == p.support == p.high and p.certain and p.exact


@pytest.mark.parametrize("arguments", [
    (TERMS, (20, 10), (1, 1), (0, 0)), (TERMS, (10, 12), (1, 1), (0.5, 0)), (("A", "A"), (1,), (0,), (0,)),
    (("A", "B"), (float("nan"),), (0,), (0,)), (("A", "B"), (1,), (-1,), (0,)), (TERMS, (1,), (0,), (0,))])
def test_invalid_partitions(arguments):
    with pytest.raises(ValueError):
        Partition(*arguments)


@pytest.mark.parametrize("minSup", [0, -1, 1.5, 0.0, True, "1"])
def test_invalid_minSup(minSup):
    with pytest.raises(ValueError):
        mine(data(0), {"s": PART}, {a: "s" for a in data(0)}, minSup)


def test_transfer_copies_maps_and_abstains(tmp_path):
    rng = np.random.default_rng(0)
    values = rng.gamma(4, 4, 2000)
    knowledge = Knowledge(tmp_path / "k.json")
    knowledge.add(Profile.of("pm", values, "ug/m3"), PART)
    knowledge = Knowledge(tmp_path / "k.json")       # read back
    same, source, _ = knowledge.transfer(Profile.of("pm2", values * 1.05, "ug/m3"))
    assert same.bounds == PART.bounds and source.name == "pm"
    mapped, _, _ = knowledge.transfer(Profile.of("other", values * 100 + 7, "ppb"))
    assert mapped.bounds == pytest.approx((1007, 2007), rel=0.02)
    assert knowledge.transfer(Profile.of("far", values + 500, "ug/m3")) is None


class Model:
    def __init__(self, answer):
        self.answer, self.seen = answer, None

    def structured(self, messages, schema, system=None):
        self.seen = messages
        return self.answer


def test_model_proposal_and_fallback():
    profile = Profile.of("t", np.arange(100.0), "C")
    good = Model({"terms": ["Cold", "Hot"], "bounds": [25], "widths": [3], "tolerances": [2], "reason": "norm"})
    assert PartitionAgent(model=good).propose(profile)[0].terms == ("Cold", "Hot")
    bad = Model({"terms": ["Cold"], "bounds": [25], "widths": [3], "tolerances": [2], "reason": ""})
    partition, reason = PartitionAgent(model=bad).propose(profile)
    assert partition.source == "quantiles" and "no valid partition" in reason


def test_pipeline_approval_learning_and_explanation():
    columns = data(3)
    refused = Fantom(approve=lambda *a: False)
    with pytest.raises(PermissionError):
        refused.run(columns, 0.1)
    assert not refused.knowledge.entries
    system = Fantom(approve=lambda *a: True)
    groups = {a: "g" for a in columns}
    first = system.run(columns, 0.1, groups=groups)
    assert first.patterns and first.verification["checked"] == len(first.patterns)
    assert "co-occurrence" in first.explain(1)[0]
    second = system.run(columns, 0.1, groups={a: "h" for a in columns})
    assert second.reasons["h"].startswith("transferred from g")
