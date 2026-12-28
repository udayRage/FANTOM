"""What a client and a server of transfer learning exchange: records of runs, reduced to plain facts and checked on both sides.

A record holds no rows, labels, file names, patterns, times or messages. The checksums that identify a task and a
database are replaced by keyed ones, so that nobody else can recognise a database by them.
"""

import gzip
import hashlib
import hmac
import json
import math
import os
import re
from pathlib import Path

from atfpm.agent.experience import COLUMNS, OWN
from atfpm.agent.features import NAMES
from atfpm.agent.hardware import FIELDS as HARDWARE
from atfpm.agent.hardware import plain
from atfpm.agent.schema import COOCCURRENCE, REQUIRED, SPACE, canonical

FIELDS = ("task", "source", "family", "parameters", "features", "execution", "status", "seconds", "cpuSeconds",
          "searchMemoryMB", "patterns", "version", "algorithm", "chosenBy", "recommended", "accepted", "validation", "optional",
          "limits", "peakMemoryMB", "communicationMB", "energyJoule", "hardware")
STATES = ("ok", "timeout", "memory", "patterns", "declined")
ORIGINS = ("default", "memory", "transfer", "transfer and trial runs")
THRESHOLDS = {*COOCCURRENCE, *REQUIRED["coverage"]} - {"neighbours"}
MODEL, SETTINGS = "shared.jsonl.gz", "server.json"
LARGEST = 512 * 2**20                                # bytes of an unpacked model


def anonymous(run: dict, salt: str) -> dict:
    """The part of a run that may leave this computer."""
    keyed = lambda text: hmac.new(salt.encode(), str(text).encode(), hashlib.sha256).hexdigest()[:20]
    return {name: run.get(name) for name in FIELDS} | {"algorithm": run.get("algorithm") or OWN, "task": keyed(run["task"]), "source": keyed(run["source"])}


def key(record: dict) -> str:
    """The same for equal records."""
    return hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()


def _number(value, low=-math.inf, high=math.inf, whole=False) -> bool:
    return (isinstance(value, int if whole else (int, float)) and not isinstance(value, bool) and low <= value <= high
            and math.isfinite(value))


def _identifier(value) -> bool:
    return isinstance(value, str) and len(value) == 20 and set(value) <= set("0123456789abcdef")


def _name(value) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9+_.-]{0,39}", value) is not None


def _table(value, good, most: int = 40) -> bool:
    return isinstance(value, dict) and len(value) <= most and all(_name(k) and good(v) for k, v in value.items())


def _thresholds(value) -> bool:
    return _table(value, lambda x: _number(x, 0, 1e15)) and value.keys() <= THRESHOLDS


def _settings(execution) -> bool:
    if not (isinstance(execution, dict) and execution.keys() == SPACE.keys() and _number(execution["workers"], 1, 4096, True)):
        return False
    if any(execution[name] is not None and execution[name] not in options
           for name, (options, _) in SPACE.items() if name != "workers") or canonical(execution) != execution:
        return False
    return not any(execution[name] is None and (condition is None or condition(execution))
                   for name, (_, condition) in SPACE.items())


def _hardware(value) -> bool:
    name = lambda x: isinstance(x, str) and plain(x) == x
    return value is None or isinstance(value, dict) and value.keys() == set(HARDWARE) and all(
        x is None or name(x) or _number(x, 0, 1e9) or isinstance(x, list) and len(x) <= 64 and all(map(name, x))
        for x in value.values())


def _decisions(record) -> bool:
    """Who chose what, what was recommended and accepted, and under which limits."""
    recommended, limits = record["recommended"], record["limits"]
    return ((record["chosenBy"] is None or _table(record["chosenBy"], lambda x: x in ("user", "agent", "experiment")))
            and (recommended is None or isinstance(recommended, dict)
                 and recommended.keys() == {"parameters", "execution", "origin"} and recommended["origin"] in ORIGINS
                 and _thresholds(recommended["parameters"]) and _settings(recommended["execution"]))
            and (record["accepted"] is None or isinstance(record["accepted"], bool))
            and record["validation"] in (None, "validated", "partial", "failed")
            and (record["optional"] is None or _table(record["optional"], lambda x: isinstance(x, bool)))
            and (limits is None or _table(limits, lambda x: x is None or _number(x, 0, 1e15))))


def valid(record) -> bool:
    """Whether a record has exactly the expected fields with possible values, so that the models can learn from it."""
    if not isinstance(record, dict) or record.keys() != set(FIELDS):
        return False
    features, execution, parameters = record["features"], record["execution"], record["parameters"]
    if not (isinstance(features, dict) and features.keys() == set(NAMES)
            and all(_number(x, -1e12, 1e12) for x in features.values())):
        return False
    if not _name(record["algorithm"]) or not _decisions(record) or not _hardware(record["hardware"]) or not (
            parameters is None or _thresholds(parameters)):
        return False
    other = lambda x: x is None or isinstance(x, bool) or _number(x, -1e15, 1e15)
    if not (_settings(execution) if record["algorithm"] == OWN else _table(execution, other)):
        return False
    if not all(record[name] is None or _number(record[name], 0, 1e15)
               for name in ("peakMemoryMB", "communicationMB", "energyJoule")):
        return False
    if not (_identifier(record["task"]) and _identifier(record["source"]) and isinstance(record["version"], str)
            and len(record["version"]) <= 20 and record["family"] in (None, *REQUIRED)):
        return False
    costs = [record[name] for name in ("seconds", "cpuSeconds", "searchMemoryMB")]
    if record["status"] == "ok":
        if record["algorithm"] != OWN:               # another program may not measure everything
            return all(x is None or _number(x, 0, 1e15) for x in (record["patterns"], *costs))
        return (_number(record["patterns"], 0, 1e15, True) and _number(costs[0], 1e-9, 1e9) and _number(costs[2], 1e-3, 1e9)
                and (costs[1] is None or _number(costs[1], 0, 1e12)))
    return record["status"] in STATES[1:] and record["patterns"] is None and costs == [None] * 3


def pack(lines) -> bytes:
    """A model: one JSON record per line, compressed. The same records give the same bytes."""
    return gzip.compress("".join(line + "\n" for line in lines).encode(), 6, mtime=0)


def unpack(data: bytes) -> list[dict]:
    """The valid records of a model."""
    import io
    with gzip.open(io.BytesIO(data)) as file:
        text = file.read(LARGEST + 1)
    if len(text) > LARGEST:
        raise ValueError("the model is too large")
    return [record for record in map(json.loads, text.splitlines()) if valid(record)]


def writeSafely(path: Path, data: bytes, mode: int = 0o600) -> None:
    """Replace a file as a whole, so that no reader sees a part of it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        with open(os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, mode), "wb") as file:
            file.write(data)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def downloaded(folder: Path, own: list[dict]) -> list[dict]:
    """The runs of other computers in the model that was downloaded last; those of this computer are left out."""
    path = Path(folder) / MODEL
    if not path.exists():
        return []
    settings = Path(folder) / SETTINGS
    try:
        salt = json.loads(settings.read_text(encoding="utf-8"))["salt"]
    except (OSError, ValueError, KeyError):          # not connected, or the settings belong to another user
        salt = None
    known = {key(anonymous(run, salt)) for run in own} if salt else set()
    return [dict.fromkeys(COLUMNS) | record for record in unpack(path.read_bytes())
            if key(record) not in known]
