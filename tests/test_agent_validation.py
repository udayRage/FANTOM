"""The validator must accept every correct result and refute every damaged one."""

import random

import pytest

from fantom import Neighbours, mine, mineCoverage
from fantom.agent.validation import certify, validate
from fantom.data.synthetic import randomDatabase

NEAR = Neighbours({f"i{a}": [f"i{b}" for b in range(6) if abs(a - b) in (1, 2)] for a in range(6)})
CASES = [dict(minSup=2), dict(minSup=0.05), dict(minSup=1, minAllConf=0.2), dict(minSup=1, maxPer=25),
         dict(minSup=1, maxIAT=4, minPS=3), dict(minSup=1, termsPerItem=1), dict(minSup=1, maxLength=2),
         dict(minSup=1, maxPer=30, minAllConf=0.1, maxIAT=5, minPS=0.05, termsPerItem=2)]


def patternsOf(found):
    return {tuple(sorted(labels)): dict(measures) for labels, measures in found}


@pytest.mark.parametrize("near", [None, NEAR], ids=["anywhere", "neighbours"])
@pytest.mark.parametrize("parameters", CASES, ids=lambda p: "-".join(p))
def test_correct_and_damaged_results(parameters, near):
    rng = random.Random(0)
    for seed in range(3):
        database = randomDatabase(60, 6, 0.6, True, seed=seed)
        patterns = patternsOf(mine(database, **parameters, neighbours=near))
        assert certify(database, parameters, patterns, near)["status"] == "exact"
        assert len(patterns) > 3
        for victim in rng.sample(sorted(patterns), 3):
            assert certify(database, parameters, {k: v for k, v in patterns.items() if k != victim},
                           near)["status"] == "refuted"
            wrong = patterns | {victim: patterns[victim] | {"support": patterns[victim]["support"] + 1e-6}}
            assert certify(database, parameters, wrong, near)["status"] == "refuted"
    loose = patternsOf(mine(database, **parameters | {"minSup": 0.001}, neighbours=near))
    if len(loose) > len(patterns):
        assert certify(database, parameters, loose, near)["status"] == "refuted"


def test_coverage_and_limits():
    database = randomDatabase(40, 4, 0.5, seed=1)
    parameters = dict(minRF=0.05, minCS=0.3, maxOR=0.6)
    patterns = patternsOf(mineCoverage(database, **parameters))
    assert patterns and validate(database, "coverage", parameters, patterns)["status"] == "validated"
    patterns.popitem()
    assert validate(database, "coverage", parameters, patterns)["status"] == "failed"
    patterns = patternsOf(mine(database, 1))
    assert validate(database, "frequent", {"minSup": 1}, patterns, seconds=0)["status"] == "partial"
