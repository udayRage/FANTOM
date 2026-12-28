"""The Execution agent: runs searches in a separate process, within limits, and measures them."""

import json
import os
import signal
import subprocess
import sys
from pathlib import Path


class ExecutionError(RuntimeError):
    """The worker process ended unexpectedly."""


class Session:
    """A worker process for one database file (see :mod:`atfpm.agent.worker`)."""

    def __init__(self, database: str | os.PathLike, neighbours=None):
        root = str(Path(__file__).resolve().parents[2])
        environment = dict(os.environ, PYTHONPATH=os.pathsep.join(
            [root, *filter(None, [os.environ.get("PYTHONPATH")])]))
        self._process = subprocess.Popen([sys.executable, "-m", "atfpm.agent.worker", str(database)], text=True,
                                         stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                         env=environment, start_new_session=True)
        self._read()
        if neighbours is not None:
            self._write({"neighbours": {item: sorted(others) for item, others in neighbours.relation.items()}})

    def _write(self, message):
        self._process.stdin.write(json.dumps(message) + "\n")
        self._process.stdin.flush()

    def _read(self):
        line = self._process.stdout.readline()
        if not line:
            raise ExecutionError(f"the worker process ended: {self._process.stderr.read()[-500:]}")
        return json.loads(line)

    def run(self, family: str, parameters: dict, execution: dict, timeout: float | None = None,
            memoryMB: float | None = None, output: str | os.PathLike | None = None,
            maxPatterns: int | None = None) -> dict:
        """The measurements of one run, with the status ok, timeout, memory, patterns (too many) or error."""
        self._write({"family": family, "parameters": parameters, "execution": execution, "timeout": timeout,
                     "memoryMB": memoryMB, "output": None if output is None else str(output),
                     "maxPatterns": maxPatterns})
        result = self._read()
        if result.get("lengths"):
            result["lengths"] = {int(size): number for size, number in result["lengths"].items()}
        return result

    def close(self):
        """End the worker process and any run in it."""
        if self._process.poll() is None:
            try:
                os.killpg(self._process.pid, signal.SIGKILL)      # the group that this object started, run included
            except ProcessLookupError:
                pass
        self._process.wait()
        for pipe in (self._process.stdin, self._process.stdout, self._process.stderr):
            try:
                pipe.close()
            except BrokenPipeError:
                pass

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
