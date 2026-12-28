"""The experience repository: every measured run, successful or not, as the training data of the recommender."""

import datetime
import gzip
import json
import os
import sqlite3
from pathlib import Path

JST = datetime.timezone(datetime.timedelta(hours=9), "JST")
PACKAGED = Path(__file__).with_name("experience.jsonl.gz")
COLUMNS = ("task", "source", "features", "execution", "status", "seconds", "cpuSeconds", "searchMemoryMB", "patterns",
           "digest", "message", "version", "time")


def home() -> Path:
    """The folder of ATFPM: ``$ATFPM_HOME``, or ``~/.cache/atfpm``."""
    return Path(os.environ.get("ATFPM_HOME", Path.home() / ".cache" / "atfpm"))


class Experience:
    """An SQLite file on this computer. ``task`` identifies a database with its thresholds by a checksum, and
    ``source`` groups databases of the same origin, which must not be split between training and testing."""

    def __init__(self, path: str | os.PathLike | None = None):
        self.path = Path(path) if path else home() / "experience.sqlite"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as connection:
            connection.execute(f"CREATE TABLE IF NOT EXISTS runs (id INTEGER PRIMARY KEY, {', '.join(COLUMNS)})")

    def _connect(self):
        return sqlite3.connect(self.path, timeout=30)

    def add(self, task: str, source: str, features: dict, execution: dict, result: dict) -> None:
        """Store the measurements of one run."""
        from atfpm.agent import VERSION
        values = {"task": task, "source": source, "features": json.dumps(features), "execution": json.dumps(execution),
                  "version": VERSION, "time": datetime.datetime.now(JST).isoformat(timespec="seconds"),
                  **{name: result.get(name) for name in ("status", "seconds", "cpuSeconds", "searchMemoryMB", "patterns",
                                                         "digest", "message")}}
        with self._connect() as connection:
            connection.execute(f"INSERT INTO runs ({', '.join(COLUMNS)}) VALUES ({', '.join('?' * len(COLUMNS))})",
                               [values[name] for name in COLUMNS])

    def runs(self, packaged: bool = True) -> list[dict]:
        """All runs, those that come with ATFPM first."""
        found = []
        if packaged and PACKAGED.exists():
            with gzip.open(PACKAGED, "rt", encoding="utf-8") as file:
                found = [json.loads(line) for line in file]
        with self._connect() as connection:
            for row in connection.execute(f"SELECT {', '.join(COLUMNS)} FROM runs ORDER BY id"):
                run = dict(zip(COLUMNS, row))
                found.append(run | {"features": json.loads(run["features"]), "execution": json.loads(run["execution"])})
        return found

    def export(self, path: str | os.PathLike) -> int:
        """Write the runs of this file, without times and messages, as compressed JSON lines."""
        runs = self.runs(packaged=False)
        with gzip.open(path, "wt", encoding="utf-8") as file:
            for run in runs:
                file.write(json.dumps({k: v for k, v in run.items() if k not in ("time", "message")}) + "\n")
        return len(runs)
