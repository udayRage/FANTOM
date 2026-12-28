# ATFPM

Agentic Transfer-learning for Fuzzy Pattern Mining: agentic AI and transfer learning for pattern mining in fuzzy
datasets.

The mining core replaces the CPU programs for fuzzy data in [PAMI](https://github.com/UdayLab/PAMI) by one
compiled, multithreaded search, whose constraints can be combined freely. On top of it, agents plan, tune, run, check
and explain an experiment, and transfer to a new dataset what earlier ones have taught (see [Agents](#agents)). An early
experiment is in `prototype/`.

Install it with `pip install atfpm`, or `pip install "atfpm[all]"` with the agents and figures. It needs Python 3.12 or later.
The [website](https://udayrage.github.io/FANTOM/) shows every notebook with its results.

```python
import atfpm

database = atfpm.FuzzyDatabase.fromRows(
    [["PM2.5.High", "NO2.High"], ["PM2.5.High", "NO2.Low"], ["PM2.5.High", "NO2.High"]],
    [[0.8, 0.6], [0.5, 1.0], [0.9, 0.7]], stamps=[1, 2, 4])          # or FuzzyDatabase.fromFile("database.txt")
for parameter in atfpm.parameters(database):                        # what this database needs and allows
    print(parameter.name, parameter.status, parameter.reason)
patterns = atfpm.mine(database, minSup=1, maxPer=3)
print(patterns.top(3))
```

In a terminal: `python -m atfpm database.txt` describes the database and its parameters, and
`python -m atfpm database.txt --minSup 0.1 --maxPer 24` mines it.

If you know how many patterns you want, but no threshold, ask for the strongest ones. A large result can be condensed:

```python
best = atfpm.mineTopK(database, k=20, minLength=2, maxPer=3)        # exact, ties included
patterns.closed(), patterns.maximal()                                # without the patterns that others imply
patterns.rules(minConf=0.6, minLift=1.2)                             # fuzzy association rules
```

## Input files

A database is a text file with one row per line: the labels, a colon, and the degree of every label in the same order.
Labels and degrees are separated by tabs (or by another `sep`). A label is `item.term`, and a degree lies between 0 and 1.
The kind of database is recognised from the first row.

| Kind | A row is | Example (gaps are tabs) |
|---|---|---|
| transactional | a transaction | `a.Low  b.High:0.8  0.3` |
| temporal | a transaction that starts with its timestamp, an int | `5  a.Low  b.High:0.8  0.3` |
| segmented | a segment, such as a day, that starts with the position of every label | `1  2:a.Low  b.High:0.8  0.3` |

A file of neighbours holds an item and then its neighbours on every line, separated by tabs. For a table of numbers, use
`fuzzifyTable`, and for a file of quantities `fuzzifyFile`; see `notebooks/01_membership_functions.ipynb`.

## Notebooks

`notebooks/` has one executed notebook for every algorithm, each with a small example that can be checked by hand, real data and
a parameter study. To run them:

```
git clone https://github.com/veenaRage/atfpm.git
cd atfpm
pip install -e ".[notebooks]"
jupyter lab notebooks
```

| Notebook | Algorithm in PAMI | Data |
|---|---|---|
| `01_membership_functions` | the converters | supermarket |
| `02_frequent_patterns` | FFI-Miner, MFFI-Miner | supermarket |
| `03_correlated_patterns` | FCP-growth | supermarket |
| `04_periodic_patterns` | FPFP-Miner | PM2.5 in Japan |
| `05_partially_periodic_patterns` | FPPFP-Miner, two-phase baseline | rain in Japan |
| `06_segment_periodic_patterns` | F3P-Miner | PM2.5, cut into days |
| `07_georeferenced_patterns` | FFSP-Miner | rain in Japan |
| `08_georeferenced_periodic_patterns` | FGPFP-Miner | PM2.5 in Japan |
| `09_coverage_patterns` | FuzzyCMine | supermarket |
| `10_fewer_and_better_patterns` | new: top-k, closed, maximal, rules | supermarket, rain |
| `11_agents_and_transfer_learning` | the agents | PM2.5, simulated readings |

The data come from the [dataset page](https://u-aizu.ac.jp/~udayrage/download.html). `atfpm.data.datasets.load("pollution", rows=2160)`
downloads only as much of a file as it needs and keeps it in `~/.cache/atfpm/datasets`.
The agents keep their experiments and experience in `~/.cache/atfpm`. Set `ATFPM_HOME` to use another folder for both.

## Hierarchy

| Package | Content |
|---|---|
| `atfpm.data` | the fuzzy database (transactional, temporal, segmented), neighbourhoods (files or distances), profile, public and synthetic data |
| `atfpm.fuzzify` | membership functions, and conversion of tables and files of quantities |
| `atfpm.patterns` | the pattern families by question: `occurrence`, `time`, `space`, `cover` |
| `atfpm.engine` | the two searches (co-occurrence, coverage), top-k, exact arithmetic, results |
| `atfpm.agent` | the agents, transfer learning, validation, experience and command line |
| `atfpm.baselines`, `atfpm.visualise` | methods for ablation studies; figures and maps |

## Agents

```python
from atfpm.agent import AtfpmAgent

agent = AtfpmAgent()                                       # asks in the terminal before the full run
result = agent.mine("database.txt", minSup=0.05, maxPer=100, maxRuntime=60, maxMemory=2000)
result = agent.run("database.txt", "periodic patterns with maxPer 100, about 200 patterns")     # minSup is advised
result = agent.run(table, units="µg/m³", request="frequent patterns")      # a table of numbers: also the fuzzy terms
print(result.summary(), result.patterns())
```

In a terminal: `python -m atfpm.agent database.txt "periodic patterns with maxPer 100"`. Install with
`pip install "atfpm[agent]"`; the agents need Linux.

The behaviour follows `PAMI.agent`: the plan is approved before the full run, runs take place in a separate process with
limits of time and memory, a result is checked independently, and every number in the report cites an entry of a ledger.

| Agent | Task |
|---|---|
| Dataset | profiles the data; proposes membership functions for a table of numbers |
| Requirement | turns a request into a task: by rules, or with a language model |
| Configuration | transfers thresholds and execution settings from the experience |
| Optimization | adapts the settings with a few trial runs on a sample, if the full run is long enough to pay for them |
| Execution | runs the search in its own process and measures it |
| Monitoring | classifies failures (algorithmic, infrastructure, invalid) and decides on a retry |
| Validation | recomputes the result without the engine; `exact` means proven neither wrong nor incomplete |
| Reporting | writes the report and explains patterns with computed numbers only |
| Learning | stores every run, and the membership functions that a person approved |

**Two kinds of parameters.** Thresholds and membership functions define the result. They are proposed and approved, never
tuned for speed. Only execution settings, which cannot change the patterns, are optimised.

**Transfer learning.** Each kind of knowledge can abstain if no earlier dataset is similar enough:

| Knowledge | Method |
|---|---|
| membership functions | the nearest earlier attribute by quantiles; same unit: boundaries kept, else moved to the same quantiles |
| `minSup` for a wanted number of patterns | a learned curve, corrected after every run by the error that the run reveals |
| execution settings | a model of the earlier runs, plus a Gaussian process of its errors on the new dataset (Bayesian optimisation) |

**Modes.** `agent.learn(...)` runs a task with many settings to gain experience, `agent.recommend(...)` stops before the
full run, and `Policy(autonomy="full")` works without asking, within the limits.

**Language model.** None is needed. `LocalProvider(url)` uses a local server, and `AnthropicProvider()` uses Claude. A model
gets the request and aggregates, never rows; a remote one needs `Policy(allowRemote=True)`. A threshold that the request
does not state is rejected, and so is an explanation with a number that was not computed.

### Does the transfer help?

Nine sources (six synthetic families; blocks of PM2.5, vegetation and rain data) were each held out in turn, and the models
were trained on the others (`benchmarks/evaluate_transfer.py`).

| Question | Transfer | Without | Best possible |
|---|---|---|---|
| Runs until `minSup` gives the wanted number of patterns (228 searches) | 2.8 | 4.3 (bisection with interpolation) | 1 |
| ... for georeferenced patterns (260 searches) | 2.5 | 4.0 | 1 |
| Runtime relative to the default settings (95 tasks, geometric mean) | 0.79 | 0.77 (same model without dataset features) | 0.53 |
| ... for the 15 tasks of 0.5 s or more | 0.45 | 0.42 | 0.31 |
| ... for georeferenced patterns (92 tasks) | 0.86 | 0.89 | 0.62 |
| Tasks that became more than 5% slower (of 95 and 92) | 2 and 2 | 28 and 34 | 0 |

For `minSup`, the transfer saves about a third of the runs. For execution settings, knowing the dataset does not make the average
run faster than one fixed learned setting; its benefit is that it rarely makes a run slower.

The averages count only searches in which both methods met the goal. The settings of the search, such as the similarity
limit, were chosen while looking at these sources, so new data may give a smaller gain. The runtimes were measured on one shared
computer with at most 4 threads, and most of the gain in runtime comes from the number of threads. Coverage
patterns are not in the experience yet: there the agent uses defaults until it has runs of its own.
The transfer of membership functions has been tested for correctness, but not for its benefit to users.

**Not built:** federated learning, which should follow only after the central model is validated on more real data; energy
measurement; GPU and distributed execution.

## Parameters

| Parameter | Status | Depends on |
|---|---|---|
| `minSup` | **compulsory** for every co-occurrence search | nothing |
| `minRF`, `minCS`, `maxOR` | **compulsory** for coverage | nothing |
| a `Partition` | **compulsory** if the data are quantities | the data hold no degrees yet |
| `maxPer` | optional | timestamps |
| `maxIAT` with `minPS` | optional, given together | distinct timestamps |
| `neighbours` | optional | items with a location; `Neighbours.fromCoordinates(items, km)` computes them |
| `minAllConf`, `termsPerItem`, `maxLength` | optional | several items, or several terms per item |

Always active, without a parameter: at most one term of an item per pattern, exact sums, all pruning techniques. Chosen
from the data: the kind of database, the way in which two lists are joined, and the number of threads.

## Where PAMI's programs went

| PAMI | ATFPM |
|---|---|
| `MFFIMiner` | `mine(db, minSup)` |
| `FFIMiner` | `mine(db, minSup, termsPerItem=1)` |
| `FCPGrowth` | `mine(db, minSup, minAllConf=..., termsPerItem=1)` after `fuzzifyFile(path, CLASSIC)` |
| `FPFPMiner` | `mine(db, minSup, maxPer=..., termsPerItem=1)` |
| `FPPFPMiner` | `mine(db, minSup, maxIAT=..., minPS=..., termsPerItem=1)` |
| `FPPFPTwoPhase` | `baselines.twoPhase(...)` |
| `F3PMiner` | `mine(db, minSup, termsPerItem=1)` on a segmented database |
| `FFSPMiner`, `FGPFPMiner` | `mine(db, minSup, neighbours=..., [maxPer=...,] termsPerItem=1)` |
| `FuzzyCMine` | `mineCoverage(db, minRF, minCS, maxOR)` |
| `transactionalToFuzzy`, `temporalToFuzzy`, `utilityToFuzzy`, `convertMultiTSIntoFuzzy` | `fuzzifyFile(path, partition, layout)` |
| `FuzzyDatabase`, `MultipleTimeSeriesFuzzyDatabaseStats` (statistics) | `profile(db)` |
| `FuzzyDatabase` (generator), `visualizeFuzzyPatterns` | `data.synthetic.randomDatabase`, `visualise.patternMap` |
| the six `cu...` programs (CUDA) | not ported; the same patterns are found on the CPU |

## Differences from PAMI

- All terms of an item are kept by default. PAMI's default, the strongest term only, is `termsPerItem=1`.
- `maxPer` is always a duration. A float `maxPer` was a proportion of the number of rows in `FPFPMiner`.
- A float `minSup` is always a proportion, also in the spatial families.
- A neighbourhood must be symmetric, or `asymmetric="either"` or `"mutual"` must say how to read it.
- `Point(139.7 35.6)` without a term is one item; PAMI cuts it at the full stop.
- Degrees are exact up to nine decimals and rounded beyond.
- Fuzzification does not round the degrees; PAMI's converters round to two decimals.

## Development

[CONTRIBUTING.md](https://github.com/veenaRage/atfpm/blob/main/CONTRIBUTING.md) explains how to set up, test and propose a change, and
[CHANGELOG.md](https://github.com/veenaRage/atfpm/blob/main/CHANGELOG.md) lists what changed.

`tests/cases/*.json` holds small databases with parameters and expected results for every algorithm. The results come from an
independent enumeration (`tests/make_cases.py`), not from ATFPM. `ATFPM_NOTEBOOKS=1 python -m pytest tests/test_notebooks.py` also
runs the notebooks, which downloads data. `.github/workflows/tests.yml` runs the tests on Python 3.12 and 3.14.

Python 3.12 or later. `python -m pytest` compares every combination of constraints with an enumeration of the
definitions, and all miners above with recorded results of PAMI (`benchmarks/pami_reference.py`). The first call after
an installation compiles the search, which takes about ten seconds; the compiled code is then kept.

### Releases

Every push to `main` is released by `.github/workflows/publish.yml`: if the tests pass, the package goes to TestPyPI, is installed
from there and tried, and then goes to PyPI. The version is the `MAJOR.MINOR` of `pyproject.toml` followed by the number of
commits, so it grows by itself. To release from your own computer, with your tokens in `~/.pypirc`, run `./release.sh`;
`./release.sh --help` lists the options. The workflow needs the repository secrets `TEST_PYPI_API_TOKEN` and `PYPI_API_TOKEN`.
