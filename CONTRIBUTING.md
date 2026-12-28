# Contributing

Problems and ideas are welcome as [issues](https://github.com/veenaRage/atfpm/issues). For a problem, give the version of ATFPM and
Python, a small database and the call that shows it.

## Set up

Python 3.12 or later is needed, and Linux for the agents.

```
git clone https://github.com/veenaRage/atfpm.git
cd atfpm
python -m venv .venv && source .venv/bin/activate
pip install -e ".[test]" ruff
```

## Check a change

```
python -m pytest                                              # the tests
ruff check .                                                  # unused names and missing descriptions
ATFPM_NOTEBOOKS=1 python -m pytest tests/test_notebooks.py    # also runs the notebooks; downloads data
(cd prototype && python -m pytest)                            # the early prototype
```

- A new constraint or family needs a comparison with the enumeration in `tests/reference.py`.
- Execution settings may change the runtime, never the patterns.
- After changing an algorithm or its output, run `python docs/multimedia/build.py` to draw the pictures and animations again.
- After changing a notebook, run it from top to bottom, then `pip install nbconvert` and `python docs/build.py`.
- Add a line to `CHANGELOG.md` if users will notice the change.

## Propose it

Work on a branch and open a pull request to `main`. GitHub runs the tests. **Every merge to `main` is released to PyPI**, so merge only
what is ready for users.
