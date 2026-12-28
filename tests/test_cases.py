"""The stored test cases: known databases, parameters and results for every algorithm (see ``make_cases.py``)."""

import inspect
import json
from pathlib import Path

import pytest

import make_cases
import reference
from fathom import Execution, FuzzyDatabase, Neighbours, patterns
from fathom.agent.validation import validate

CASES = [(path.stem, case) for path in sorted(Path(__file__).with_name("cases").glob("*.json"))
         for case in json.loads(path.read_text(encoding="utf-8"))]
SETTINGS = [Execution(workers=1), Execution(workers=3, join="row", restingBound=False),
            Execution(workers=2, join="column", gallop=0, order="count")]


@pytest.mark.parametrize("family, case", CASES, ids=[f"{family}: {case['case']}" for family, case in CASES])
def test_case(family, case, tmp_path):
    path = tmp_path / "database.txt"
    path.write_text("\n".join(case["database"]) + "\n", encoding="utf-8")
    database, neighbours = FuzzyDatabase.fromFile(path), None
    expected = {tuple(entry.pop("pattern")): entry for entry in map(dict, case["expected"])}
    arguments = dict(case["parameters"])
    if "neighbours" in case:
        arguments["neighbours"] = neighbours = Neighbours(case["neighbours"])
    for settings in [None] if family == "coverage" else SETTINGS:
        found = getattr(patterns, family)(database, **arguments, **({} if settings is None else {"execution": settings}))
        assert {labels: pytest.approx(measures, rel=1e-9) for labels, measures in found} == expected
        assert len(found) == len(expected)
    result = {labels: measures for labels, measures in found}
    assert validate(database, family, case["parameters"], result, neighbours)["status"] == "validated"


def test_stored_results_are_those_of_the_reference(monkeypatch):
    monkeypatch.setattr(reference, "SCALE", 10**9)
    for family, case in CASES:
        assert make_cases.expect(family, case["database"], case["parameters"]) == case["expected"]


def test_every_family_has_cases():
    families = {name for name, f in inspect.getmembers(patterns, inspect.isfunction)} & set(patterns.__all__) | {"coverage"}
    assert {family for family, _ in CASES} == families


def test_a_result_computed_by_hand():
    """PM.High and NO2.High: min(0.8, 0.6) + min(0.7, 0.5) + min(0.9, 0.4) + min(0.5, 0.5) = 0.6 + 0.5 + 0.4 + 0.5 = 2.
    They occur at the hours 1, 2, 5 and 6 of 9, so that the longest absence is 3 hours."""
    rows, stamps = reference.read("\n".join(make_cases.HOURS[:3]
                                            + ["5\tPM.High\tNO2.High\tNO2.Low\tWind.Low:0.9\t0.4\t0.2\t0.6"]
                                            + make_cases.HOURS[4:]))
    names = [list(row) for row in rows]
    database = FuzzyDatabase.fromRows(names, [[float(x) for x in row.values()] for row in rows], stamps)
    assert patterns.periodic(database, 2, 3)["NO2.High", "PM.High"] == {"support": 2.0, "periodicity": 3}
    with pytest.raises(KeyError):
        patterns.periodic(database, 2, 2)["NO2.High", "PM.High"]
