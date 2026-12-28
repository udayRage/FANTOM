"""The public databases of https://u-aizu.ac.jp/~udayrage/download.html, for examples and experiments.

If you use them, cite the works that the page names. A file is read only as far as it is needed, and what was read is
kept in ``~/.cache/fantom/datasets`` (or ``$FANTOM_HOME/datasets``).
"""

import os
import urllib.request
from pathlib import Path

URL = "https://u-aizu.ac.jp/~udayrage/datasets/"
DATASETS = {                                         # name -> (path, layout of the file, description)
    "pollution": ("fuzzyTemporalDatabase/FuzzyTemporal_pollution_15.csv", "fuzzy",
                  "hourly PM2.5 above 15 µg/m³ at stations in Japan; Low, Medium, High"),
    "rain": ("fuzzyTemporalDatabase/FuzzyTemporal_japan_minRain1.csv", "fuzzy", "rainfall in Japan on a grid"),
    "vegetation": ("fuzzyTemporalDatabase/FuzzyTemporal_modisNDVI.csv", "fuzzy", "vegetation index (NDVI) on a grid"),
    "enhancedVegetation": ("fuzzyTemporalDatabase/FuzzyTemporal_modisEVI.csv", "fuzzy",
                           "enhanced vegetation index (EVI) on a grid"),
    "wildfire": ("fuzzyTemporalDatabase/FuzzyTemporal_modisWildfire.csv", "fuzzy", "wildfires of the world on a grid"),
    "supermarket": ("utilityDatabases/Utility_supermarket.csv", "utility",
                    "baskets of a shop with the amount spent on every product"),
    "retail": ("utilityDatabases/Utility_retail.csv", "utility", "retail baskets with a utility for every item")}


def _pieces(path: str, timeout: float, size: int = 4 * 2**20):
    """The file piece by piece. The server reads a whole file before it answers, unless only a range is asked for."""
    first = 0
    while True:
        request = urllib.request.Request(URL + path, headers={"Range": f"bytes={first}-{first + size - 1}"})
        with urllib.request.urlopen(request, timeout=timeout) as reply:
            if reply.status != 206:                  # the server ignored the range
                yield from iter(lambda: reply.read(size), b"")
                return
            total = int(reply.headers["Content-Range"].rsplit("/", 1)[1])
            yield (piece := reply.read())
        first += len(piece)
        if first >= total or not piece:
            return


def fetch(name: str, rows: int | None = None, timeout: float = 60) -> Path:
    """The local copy of the first ``rows`` lines (all lines by default) of a dataset, downloaded if necessary."""
    if name not in DATASETS:
        raise ValueError(f"unknown dataset {name!r}; choose one of {', '.join(DATASETS)}")
    if rows is not None and (isinstance(rows, bool) or not isinstance(rows, int) or rows < 1):
        raise ValueError(f"rows={rows!r} must be an int of at least 1")
    folder = Path(os.environ.get("FANTOM_HOME", Path.home() / ".cache" / "fantom")) / "datasets"
    target = folder / f"{name}{'' if rows is None else f'-{rows}'}.txt"
    if target.exists():
        return target
    folder.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(f".{os.getpid()}.tmp")
    try:
        with open(temporary, "wb") as out:
            missing = rows
            for piece in _pieces(DATASETS[name][0], timeout):
                lines = piece.count(b"\n")
                if missing is not None and lines >= missing:
                    end = -1
                    for _ in range(missing):
                        end = piece.index(b"\n", end + 1)
                    out.write(piece[:end + 1])
                    break
                out.write(piece)
                missing = None if missing is None else missing - lines
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)
    return target


def load(name: str, rows: int | None = None, partition=None):
    """A dataset as a :class:`FuzzyDatabase`. The utility databases hold amounts and need a ``partition``."""
    from fantom.data.database import FuzzyDatabase
    from fantom.fuzzify import fuzzifyFile
    path = fetch(name, rows)
    if DATASETS[name][1] == "fuzzy":
        if partition is not None:
            raise ValueError(f"{name} is fuzzy already")
        return FuzzyDatabase.fromFile(path)
    if partition is None:
        raise ValueError(f"{name} holds amounts; give a Partition")
    return fuzzifyFile(path, partition, "utility")
