"""The record of an experiment: its states, and a ledger of every step in which each entry seals the one before it."""

import datetime
import hashlib
import json
import shutil
import uuid
from pathlib import Path

from atfpm.agent.experience import JST, home

TRANSITIONS = {
    "CREATED": {"PROFILED", "REQUIRES_USER_INPUT", "FAILED", "CANCELLED"},
    "PROFILED": {"PLANNED", "REQUIRES_USER_INPUT", "FAILED", "CANCELLED"},
    "PLANNED": {"AWAITING_APPROVAL", "EXECUTING", "RECOMMENDED", "FAILED", "CANCELLED"},
    "AWAITING_APPROVAL": {"EXECUTING", "FAILED", "CANCELLED"},
    "EXECUTING": {"VALIDATING", "COMPLETED", "FAILED", "CANCELLED"},
    "VALIDATING": {"COMPLETED", "VALIDATION_FAILED", "FAILED", "CANCELLED"},
    "RECOMMENDED": set(), "REQUIRES_USER_INPUT": set(), "COMPLETED": set(), "VALIDATION_FAILED": set(),
    "FAILED": set(), "CANCELLED": set()}


def now() -> str:
    """The present time in Japan, in ISO format."""
    return datetime.datetime.now(JST).isoformat(timespec="seconds")


class Ledger:
    """JSON lines. Every number of a report cites an entry; :meth:`verify` finds an entry that was changed later."""

    def __init__(self, path):
        self.path = Path(path)
        self.entries = [json.loads(line) for line in self.path.read_text(encoding="utf-8").splitlines()] \
            if self.path.exists() else []

    @staticmethod
    def _seal(entry):
        content = {key: value for key, value in entry.items() if key != "hash"}
        return hashlib.sha256(json.dumps(content, sort_keys=True).encode()).hexdigest()

    def record(self, agent: str, action: str, arguments=None, result=None) -> str:
        """Append an entry and return its number, such as ``L3``."""
        entry = json.loads(json.dumps({
            "id": f"L{len(self.entries) + 1}", "time": now(), "agent": agent, "action": action, "arguments": arguments,
            "result": result, "previous": self.entries[-1]["hash"] if self.entries else None}, default=str))
        entry["hash"] = self._seal(entry)
        with open(self.path, "a", encoding="utf-8") as file:
            file.write(json.dumps(entry) + "\n")
        self.entries.append(entry)
        return entry["id"]

    def verify(self) -> bool:
        """Whether no entry was changed after it was written."""
        previous = None
        for number, entry in enumerate(self.entries, 1):
            if entry["id"] != f"L{number}" or entry["previous"] != previous or entry["hash"] != self._seal(entry):
                return False
            previous = entry["hash"]
        return True


class Experiment:
    """One experiment: its folder, state and ledger."""

    def __init__(self, folder, objective: str = ""):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True)
        self.id, self.objective, self.state = self.folder.name, objective, "CREATED"
        self.history, self.ledger = [["CREATED", now(), ""]], Ledger(self.folder / "ledger.jsonl")
        self.save()

    def save(self, **more):
        """Write ``experiment.json``; ``more`` is added to it."""
        self.more = getattr(self, "more", {}) | more
        (self.folder / "experiment.json").write_text(json.dumps(
            {"id": self.id, "objective": self.objective, "state": self.state, "history": self.history} | self.more,
            indent=1, default=str), encoding="utf-8")

    def move(self, state: str, reason: str = ""):
        """Change the state, if :data:`TRANSITIONS` allows it."""
        if state not in TRANSITIONS[self.state]:
            raise ValueError(f"an experiment cannot move from {self.state} to {state}")
        self.state = state
        self.history.append([state, now(), reason])
        self.save()


class Memory:
    """The experiments on this computer: ``entries()``, ``recall(id=None)`` (the last completed one) and
    ``delete(id)``."""

    def __init__(self, folder=None):
        self.folder = Path(folder) if folder else home() / "experiments"

    def new(self, objective: str) -> Experiment:
        """Start an experiment in a folder of its own."""
        # microseconds, so that the names of experiments started in the same second also sort by time
        name = datetime.datetime.now(JST).strftime("%Y%m%dT%H%M%S%f") + "-" + uuid.uuid4().hex[:6]
        return Experiment(self.folder / name, objective)

    def entries(self) -> list[dict]:
        """All experiments, the oldest first."""
        return [json.loads(path.read_text(encoding="utf-8")) for path in sorted(self.folder.glob("*/experiment.json"))]

    def recall(self, identifier: str | None = None) -> dict | None:
        """An experiment by its id, or the last completed one."""
        found = [e for e in self.entries() if (e["id"] == identifier if identifier else e["state"] == "COMPLETED")]
        return found[-1] if found else None

    def delete(self, identifier: str) -> None:
        """Delete the folder of an experiment."""
        if identifier not in {entry["id"] for entry in self.entries()}:
            raise KeyError(f"there is no experiment {identifier!r}")
        shutil.rmtree(self.folder / identifier)
