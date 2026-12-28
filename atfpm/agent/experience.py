"""The experience repository: every measured run, successful or not, as the training data of the recommender."""

import datetime
import gzip
import json
import os
import sqlite3
from pathlib import Path

JST = datetime.timezone(datetime.timedelta(hours=9), "JST")
PACKAGED = Path(__file__).with_name("experience.jsonl.gz")
COLUMNS = ("task", "source", "family", "parameters", "features", "execution", "status", "seconds", "cpuSeconds",
           "searchMemoryMB", "patterns", "digest", "message", "version", "time")
JSON = ("parameters", "features", "execution")


def home() -> Path:
    """The folder of ATFPM: ``$ATFPM_HOME``, or ``~/.cache/atfpm``."""
    return Path(os.environ.get("ATFPM_HOME", Path.home() / ".cache" / "atfpm"))


class Experience:
    """An SQLite file on this computer. ``task`` identifies a database with its thresholds by a checksum, and
    ``source`` groups databases of the same origin, which must not be split between training and testing. ``family`` is
    the kind of patterns, such as ``periodic``, and ``parameters`` holds its thresholds as they were given. Both are None
    for runs that were stored before they were recorded."""

    def __init__(self, path: str | os.PathLike | None = None):
        self.path = Path(path) if path else home() / "experience.sqlite"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as connection:
            connection.execute(f"CREATE TABLE IF NOT EXISTS runs (id INTEGER PRIMARY KEY, {', '.join(COLUMNS)})")
            connection.commit()
            connection.execute("BEGIN IMMEDIATE")    # a file of an earlier version lacks some columns
            present = {column[1] for column in connection.execute("PRAGMA table_info(runs)")}
            for name in COLUMNS:
                if name not in present:
                    connection.execute(f"ALTER TABLE runs ADD COLUMN {name}")

    def _connect(self):
        return sqlite3.connect(self.path, timeout=30)

    def add(self, task: str, source: str, family: str, parameters: dict, features: dict, execution: dict,
            result: dict) -> None:
        """Store the measurements of one run. A neighbourhood is no threshold and is not stored."""
        from atfpm.agent import VERSION
        thresholds = {name: value for name, value in parameters.items() if name != "neighbours" and value is not None}
        values = {"task": task, "source": source, "family": family, "parameters": json.dumps(thresholds),
                  "features": json.dumps(features), "execution": json.dumps(execution),
                  "version": VERSION, "time": datetime.datetime.now(JST).isoformat(timespec="seconds"),
                  **{name: result.get(name) for name in ("status", "seconds", "cpuSeconds", "searchMemoryMB", "patterns",
                                                         "digest", "message")}}
        with self._connect() as connection:
            connection.execute(f"INSERT INTO runs ({', '.join(COLUMNS)}) VALUES ({', '.join('?' * len(COLUMNS))})",
                               [values[name] for name in COLUMNS])

    def numbered(self, after: int = 0) -> list[tuple[int, dict]]:
        """The runs of this computer whose number is larger than ``after``, with their numbers."""
        with self._connect() as connection:
            rows = connection.execute(f"SELECT id, {', '.join(COLUMNS)} FROM runs WHERE id > ? ORDER BY id", [after]).fetchall()
        found = [(number, dict(zip(COLUMNS, row))) for number, *row in rows]
        return [(number, run | {name: None if run[name] is None else json.loads(run[name]) for name in JSON})
                for number, run in found]

    def runs(self, packaged: bool = True) -> list[dict]:
        """All runs: those that come with ATFPM, those of the model that was downloaded from a server (see
        :mod:`atfpm.agent.client`), and those of this computer; without ``packaged`` only the last."""
        own = [run for _, run in self.numbered()]
        if not packaged:
            return own
        found = []
        if PACKAGED.exists():
            with gzip.open(PACKAGED, "rt", encoding="utf-8") as file:
                found = [{"family": None, "parameters": None} | json.loads(line) for line in file]
        from atfpm.agent.sharing import downloaded
        return found + downloaded(self.path.parent, own) + own

    def export(self, path: str | os.PathLike) -> int:
        """Write the runs of this file, without times and messages, as compressed JSON lines."""
        runs = self.runs(packaged=False)
        with gzip.open(path, "wt", encoding="utf-8") as file:
            for run in runs:
                file.write(json.dumps({k: v for k, v in run.items() if k not in ("time", "message")}) + "\n")
        return len(runs)
