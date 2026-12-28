"""ATFPM against the recorded results of PAMI's miners (see benchmarks/pami_reference.py).

ATFPM_PAMI_REFERENCE may name a folder with more reference databases.
"""

import json
import os
import re
from pathlib import Path

import pytest

import atfpm
from atfpm.baselines import twoPhase
from atfpm.fuzzify import CLASSIC, fuzzifyFile

FOLDER = Path(os.environ.get("ATFPM_PAMI_REFERENCE", Path(__file__).parent / "data"))
EXPECTED = json.loads((FOLDER / "pami.json").read_text())


def run(seed, name):
    load = lambda kind: atfpm.FuzzyDatabase.fromFile(FOLDER / f"{seed}.{kind}")
    near = lambda: atfpm.Neighbours.fromFile(FOLDER / f"{seed}.near")
    match name:
        case "FFIMiner":
            return atfpm.mine(load("plain"), 3, termsPerItem=1)
        case "FFIMiner2":
            return atfpm.mine(load("plain"), 0.1, termsPerItem=2)
        case "MFFIMiner":
            return atfpm.mine(load("plain"), 0.07)
        case "FCPGrowth":
            return atfpm.mine(fuzzifyFile(FOLDER / f"{seed}.quantities", CLASSIC), 3, minAllConf=0.3, termsPerItem=1)
        case "FPFPMiner":
            return atfpm.mine(load("temporal"), 2, maxPer=30, termsPerItem=1)
        case "FPPFPMiner":
            return atfpm.mine(load("temporal"), 2, maxIAT=4, minPS=5, termsPerItem=1)
        case "FPPFPTwoPhase":
            return twoPhase(load("temporal"), 2, 4, 5, termsPerItem=1).items()
        case "F3PMiner":
            return atfpm.mine(load("segmented"), 3, termsPerItem=1)
        case "FFSPMiner":
            return atfpm.mine(load("plain"), 2, neighbours=near(), termsPerItem=1)
        case "FGPFPMiner":
            return atfpm.mine(load("temporal"), 2, neighbours=near(), maxPer=40, termsPerItem=1)
        case "FuzzyCMine":
            return atfpm.mineCoverage(load("plain"), 0.1, 0.4, 0.4)


@pytest.mark.parametrize("key", EXPECTED)
def test_same_patterns_and_measures(key):
    expected = {tuple(labels): measures for labels, measures in EXPECTED[key]}
    if key.endswith("F3PMiner"):                     # PAMI writes (1,a.Low), and ATFPM (1,a).Low
        expected = {tuple(sorted(re.sub(r"\.(\w+)\)$", r").\1", x) for x in p)): m for p, m in expected.items()}
    found = {labels: list(measures.values()) for labels, measures in run(*key.split())}
    assert found.keys() == expected.keys() and expected
    for labels, measures in expected.items():
        assert found[labels][:len(measures)] == pytest.approx(measures, abs=1e-6), labels
