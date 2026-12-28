"""The agents of FANTOM. They propose, check and explain; only fantom.miner computes patterns."""

import json
from dataclasses import dataclass, field

import numpy as np

from fantom.miner import mine, witnesses
from fantom.partition import Partition
from fantom.transfer import Knowledge, Profile

SCHEMA = {
    "type": "object", "additionalProperties": False,
    "required": ["terms", "bounds", "widths", "tolerances", "reason"],
    "properties": {"terms": {"type": "array", "items": {"type": "string"}},
                   **{name: {"type": "array", "items": {"type": "number"}}
                      for name in ("bounds", "widths", "tolerances")},
                   "reason": {"type": "string"}}}
SYSTEM = ("You propose a fuzzy partition of one numeric attribute. n boundaries separate n + 1 ordered terms. widths "
          "are half-widths of the linear transitions, and tolerances say how far each boundary may reasonably move. "
          "Neighbouring transitions must not overlap: b[k] + w[k] + e[k] <= b[k+1] - w[k+1] - e[k+1]. Give in reason "
          "the standard that the boundaries come from, or say that they follow the quantiles only.")


class PartitionAgent:
    """Finds a partition: by transfer, else from a language model, else from the quantiles.

    ``model`` is any object with ``structured(messages, schema, system=...)``, such as the providers of PAMI.agent. It
    receives the profile of the attribute only.
    """

    def __init__(self, knowledge=None, model=None, maxDistance=0.5):
        self.knowledge, self.model, self.maxDistance = knowledge or Knowledge(), model, maxDistance

    def propose(self, profile):
        """(partition, reason)"""
        found = self.knowledge.transfer(profile, self.maxDistance)
        if found:
            partition, source, gap = found
            return partition, f"transferred from {source.name} (distance {gap:.3f})"
        note = ""
        if self.model is not None:
            try:
                question = json.dumps({"name": profile.name, "unit": profile.unit, "missing": profile.missing,
                                       "quantiles at 0, 5, ..., 100%": profile.quantiles})
                answer = self.model.structured([{"role": "user", "content": question}], SCHEMA, system=SYSTEM)
                return (Partition(answer["terms"], answer["bounds"], answer["widths"], answer["tolerances"],
                                  profile.unit, "language model"), "language model: " + answer["reason"])
            except Exception as error:               # mining must not depend on a model
                note = f"; the language model gave no valid partition ({type(error).__name__}: {error})"
        low, high = np.interp([1 / 3, 2 / 3], np.linspace(0, 1, len(profile.quantiles)), profile.quantiles)
        if low == high:
            raise ValueError(f"the terciles of {profile.name} coincide; give a partition for it")
        return (Partition.around(("Low", "Medium", "High"), (low, high), unit=profile.unit, source="quantiles"),
                "terciles of the values" + note)


class VerificationAgent:
    """Recomputes the reported supports from the raw values, and the bounds under the partitions that attain them.

    This checks the reported patterns; it does not prove that none is missing.
    """

    def check(self, patterns, columns, partitions, assignment, limit=1000):
        problems = []
        chosen = patterns[:limit]
        for pattern in chosen:
            targets = [("support", {name: [0.0] * len(p.bounds) for name, p in partitions.items()})]
            if pattern.exact:
                targets += [(name, witnesses(pattern.items, partitions, assignment, name == "low"))
                            for name in ("low", "high")]
            for name, shifts in targets:
                degrees = [partitions[assignment[a]].shifted(shifts[assignment[a]]).degrees(columns[a], t)[1]
                           for a, t in pattern.items]
                found = float(np.min(degrees, axis=0).sum())
                if not np.isclose(found, getattr(pattern, name), rtol=1e-9, atol=1e-9):
                    problems.append(f"{pattern.items}: {name} is {found}, not {getattr(pattern, name)}")
        return {"checked": len(chosen), "of": len(patterns), "problems": problems}


def explain(pattern, rows):
    """A sentence built from computed values only."""
    names = " and ".join(f"{attribute} is {term}" for attribute, term in pattern.items)
    share = lambda x: f"{100 * x / rows:.1f}%"
    status = ("It stays frequent under every admissible partition." if pattern.certain else
              "It is frequent under the given partition, but this is not guaranteed if the boundaries shift."
              if pattern.nominal else
              "It is not frequent under the given partition, but may become so if the boundaries shift.")
    verb = "ranges" if pattern.exact else "stays within bounds"
    return (f"{names}: the fuzzy support is {share(pattern.support)} of the rows and {verb} from {share(pattern.low)} "
            f"to {share(pattern.high)} over the admissible boundaries. {status} This is co-occurrence, not causation.")


@dataclass
class Result:
    patterns: list
    partitions: dict
    reasons: dict
    verification: dict
    rows: int
    log: list = field(default_factory=list)

    @property
    def certain(self):
        return [p for p in self.patterns if p.certain]

    @property
    def possible(self):
        return [p for p in self.patterns if not p.certain]

    def explain(self, count=5):
        return [explain(p, self.rows) for p in self.patterns[:count]]


class Fantom:
    """Profile, propose partitions, ask for approval, mine, verify, and keep the approved partitions.

    ``approve(name, partition, reason)`` returns True, False or a corrected Partition. A partition that the user gives
    needs no approval. Only given and approved partitions enter the knowledge base.
    """

    def __init__(self, approve, knowledge=None, model=None):
        self.approve = approve
        self.knowledge = knowledge or Knowledge()
        self.agent = PartitionAgent(self.knowledge, model)

    def run(self, columns, minSup, units=None, groups=None, partitions=None, maxLength=None):
        """groups: {attribute: group}; attributes of a group, such as all PM2.5 sensors, share one partition."""
        units, partitions = units or {}, dict(partitions or {})
        columns = {name: np.asarray(values, float) for name, values in columns.items()}
        assignment = {name: (groups or {}).get(name, name) for name in columns}
        reasons, log, learned = {}, [], []
        for group in dict.fromkeys(assignment.values()):
            members = [name for name in columns if assignment[name] == group]
            found = {units.get(name, "") for name in members}
            if len(found) > 1:
                raise ValueError(f"the attributes of {group} have different units: {sorted(found)}")
            profile = Profile.of(group, np.concatenate([columns[name] for name in members]), found.pop())
            if group in partitions:
                reasons[group] = "given by the user"
            else:
                partition, reasons[group] = self.agent.propose(profile)
                answer = self.approve(group, partition, reasons[group])
                if isinstance(answer, Partition):
                    partition, reasons[group] = answer, "corrected by the user"
                elif answer is not True:
                    raise PermissionError(f"the partition of {group} was not approved")
                partitions[group] = partition
            log.append(f"{group}: {reasons[group]}")
            learned.append((profile, partitions[group]))
        patterns = mine(columns, partitions, assignment, minSup, maxLength)
        verification = VerificationAgent().check(patterns, columns, partitions, assignment)
        if verification["problems"]:
            raise RuntimeError("the verification failed: " + "; ".join(verification["problems"][:3]))
        for profile, partition in learned:
            self.knowledge.add(profile, partition)
        log.append(f"{len(patterns)} patterns, {verification['checked']} verified")
        return Result(patterns, partitions, reasons, verification, len(next(iter(columns.values()))), log)
