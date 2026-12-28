"""The capacities of this computer, which are recorded with every run. No host name, address or serial number is read."""

import functools
import os
import platform
import re
from pathlib import Path

FIELDS = ("processor", "architecture", "cores", "threads", "usableThreads", "maxMHz", "cacheMB", "memoryGB",
          "availableMemoryGB", "swapGB", "memoryLimitGB", "gpus", "system", "python")


def _read(path) -> str:
    try:
        return Path(path).read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return ""


def plain(text) -> str | None:
    """A name reduced to harmless characters, or None."""
    return re.sub(r"\s+", " ", re.sub(r"[^A-Za-z0-9 @().,+/_-]", "", str(text or ""))).strip()[:80] or None


@functools.cache
def _fixed(root: str = "/") -> dict:
    root = Path(root)
    entries = [dict(re.findall(r"^([^\t:]+?)\s*:\s*(.*)$", block, re.M))
               for block in _read(root / "proc/cpuinfo").split("\n\n") if block.strip()]
    cores = {(e.get("physical id"), e["core id"]) for e in entries if "core id" in e}
    cpu = root / "sys/devices/system/cpu"
    mhz = _read(cpu / "cpu0/cpufreq/cpuinfo_max_freq")
    caches = {}
    for folder in cpu.glob("cpu[0-9]*/cache/index*"):              # caches of the highest level, each counted once
        size = re.fullmatch(r"(\d+)K", _read(folder / "size"))
        if size and _read(folder / "type") != "Instruction":
            caches.setdefault(int(_read(folder / "level") or 0), {})[_read(folder / "shared_cpu_list")] = int(size[1])
    limit = _read(root / "sys/fs/cgroup/memory.max")
    gpus = [plain(m[1]) for file in sorted(root.glob("proc/driver/nvidia/gpus/*/information"))
            if (m := re.search(r"^Model:\s*(.*)$", _read(file), re.M))]
    return {"processor": plain(next((e["model name"] for e in entries if "model name" in e), platform.processor())),
            "architecture": plain(platform.machine()), "cores": len(cores) or None, "threads": len(entries) or os.cpu_count(),
            "maxMHz": int(mhz) // 1000 if mhz.isdecimal() else None,
            "cacheMB": round(sum(caches[max(caches)].values()) / 1024, 2) if caches else None,
            "memoryLimitGB": round(int(limit) / 2**30, 2) if limit.isdecimal() else None, "gpus": gpus,
            "system": plain(f"{platform.system()} {platform.release()}"), "python": platform.python_version()}


def hardware(root: str = "/") -> dict:
    """The capacities by name; None for what this computer does not tell. ``availableMemoryGB`` is that of this moment."""
    from atfpm.engine.search import availableCpus
    memory = {name: round(int(value) / 2**20, 2)
              for name, value in re.findall(r"^(\w+):\s*(\d+) kB$", _read(Path(root) / "proc/meminfo"), re.M)}
    found = _fixed(root) | {"usableThreads": availableCpus(), "memoryGB": memory.get("MemTotal"),
                            "availableMemoryGB": memory.get("MemAvailable"), "swapGB": memory.get("SwapTotal")}
    return {name: found[name] for name in FIELDS}
