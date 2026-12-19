#!/usr/bin/env python
"""
Apply the decision rule of ``AUTO_PRIORITY`` to the harness results.

``backend_speed.py`` writes ``<label>.csv`` and ``<label>.json`` for one
machine. This script reads them and, for each metric, compares the backend
that ``optimization='auto'`` uses on that machine (the current choice) with
every other backend measured there. It prints Markdown tables and changes
nothing: a change of ``AUTO_PRIORITY`` is a code edit that cites these
results.

The rule
--------
The rule was fixed on 2026-12-18, before any full measurement. A challenger
goes ahead of the current choice for a metric on a platform only if both of
these hold:

1. Its median time is at least ``ratio`` times (1.2 by default) lower than
   the current choice's on a strict majority of the sizes where at least one
   of the two ran. A size where the challenger ran and the current choice
   did not counts for the challenger.
2. It ran out of memory (host or GPU) at no size where the current choice
   succeeded.

A challenger that runs on the CPU (numpy, numba, or torch on a machine
without a GPU) is marked ``CPU``. On a machine with a GPU, ``'auto'`` only
chooses among GPU backends, so a CPU challenger that meets the rule there
raises a design question about ``'auto'``; it is not a change of the table.

Errors and crashes other than memory are not part of the rule; they are
reported in the table so that they are not missed. Timeouts and sizes that
were not run count as sizes the challenger did not win.

The current choice is the first backend of ``AUTO_PRIORITY[metric][platform]``
that the machine could run (the table recorded in the JSON file, that is,
the table of the measured commit). On a machine without a usable GPU,
``'auto'`` uses numba when it is installed and numpy otherwise.

Usage
-----
::

    python benchmarks/compare_auto_priority.py benchmarks/results/mac-m4max.csv
    python benchmarks/compare_auto_priority.py benchmarks/results/*.csv --ratio 1.2
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path

MEMORY_FAILURES = frozenset({"host-memory", "gpu-memory"})
OTHER_FAILURES = frozenset({"error", "crash"})
#: Statuses that mean the backend cannot run on this machine at all.
ABSENT = frozenset({"unavailable", "not-implemented"})


@dataclass(frozen=True)
class Verdict:
    """Outcome of the rule for one challenger against the current choice."""

    challenger: str
    sizes: int
    wins: int
    memory_failures: tuple
    other_failures: tuple
    passes: bool
    best_ratio: float
    worst_ratio: float


def _median(row: dict) -> float:
    value = row.get("median_ms", "")
    return float(value) if value not in ("", None) else math.nan


def apply_rule(
    current: dict, challenger: dict, name: str, ratio: float = 1.2
) -> Verdict:
    """
    Apply the decision rule to one challenger.

    Parameters
    ----------
    current, challenger : dict
        ``{size_label: csv_row}`` for the current choice and the challenger,
        one metric on one machine.
    name : str
        Challenger's backend name, for the verdict.
    ratio : float
        Required speed ratio, current median over challenger median.

    Returns
    -------
    Verdict
        ``passes`` is True only when both conditions of the rule hold.

    Examples
    --------
    >>> cur = {"a": {"status": "ok", "median_ms": "3"}, "b": {"status": "ok", "median_ms": "3"}}
    >>> new = {"a": {"status": "ok", "median_ms": "1"}, "b": {"status": "ok", "median_ms": "1"}}
    >>> apply_rule(cur, new, "x").passes
    True
    """
    sizes = sorted(set(current) | set(challenger))
    considered = wins = 0
    memory, other, ratios = [], [], []
    for size in sizes:
        cur = current.get(size, {})
        new = challenger.get(size, {})
        cur_ok = cur.get("status") == "ok"
        new_ok = new.get("status") == "ok"
        if cur_ok and new.get("status") in MEMORY_FAILURES:
            memory.append(size)
        if new.get("status") in OTHER_FAILURES:
            other.append(size)
        if not (cur_ok or new_ok):
            continue
        considered += 1
        if new_ok and not cur_ok:
            wins += 1
        elif new_ok and cur_ok:
            r = _median(cur) / _median(new)
            ratios.append(r)
            if r >= ratio:
                wins += 1
    passes = considered > 0 and 2 * wins > considered and not memory
    return Verdict(
        challenger=name,
        sizes=considered,
        wins=wins,
        memory_failures=tuple(memory),
        other_failures=tuple(other),
        passes=passes,
        best_ratio=max(ratios) if ratios else math.nan,
        worst_ratio=min(ratios) if ratios else math.nan,
    )


def load(csv_path: Path) -> tuple:
    """Read one machine's CSV and its JSON record (same stem)."""
    with csv_path.open() as handle:
        rows = list(csv.DictReader(handle))
    record = json.loads(csv_path.with_suffix(".json").read_text())
    return rows, record


def current_choice(metric: str, platform: str, table: dict, by_backend: dict) -> str:
    """Backend that 'auto' uses for ``metric`` on the measured machine."""
    runnable = {
        b
        for b, sizes in by_backend.items()
        if any(r["status"] not in ABSENT for r in sizes.values())
    }
    if platform == "cpu":
        return "numba" if "numba" in runnable else "numpy"
    for backend in table.get(metric, {}).get(platform, []):
        if backend in runnable:
            return backend
    return "numba" if "numba" in runnable else "numpy"


def kind_of(per_size: dict) -> str:
    """``GPU`` or ``CPU``, from the device the backend resolved to."""
    devices = {r.get("device") for r in per_size.values() if r["status"] not in ABSENT}
    return "GPU" if devices & {"mps", "cuda"} else "CPU"


def _fmt_ratio(x: float) -> str:
    return "" if math.isnan(x) else f"{x:.2f}"


def report(csv_path: Path, ratio: float) -> str:
    """Markdown report of one machine."""
    rows, record = load(csv_path)
    platform = record["platform"]
    table = record["auto_priority"]
    sizes = list(dict.fromkeys(r["size"] for r in rows))
    lines = [
        f"## {record['label']}",
        "",
        f"Platform `{platform}`, GPU {record.get('gpu')}, CPU {record.get('cpu_model')}, "
        f"HyPyP commit {record.get('hypyp_commit')}, measured {record.get('date_utc')}.",
        "",
        "### Rule",
        "",
        "| metric | current | challenger | kind | wins / sizes | ratio range | memory failures where current ran | other failures | verdict |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    medians = []
    for metric in dict.fromkeys(r["metric"] for r in rows):
        by_backend = {}
        for r in rows:
            if r["metric"] == metric:
                by_backend.setdefault(r["backend"], {})[r["size"]] = r
        current = current_choice(metric, platform, table, by_backend)
        for backend, per_size in by_backend.items():
            if backend == current or all(
                r["status"] in ABSENT for r in per_size.values()
            ):
                continue
            v = apply_rule(by_backend.get(current, {}), per_size, backend, ratio)
            lines.append(
                f"| {metric} | {current} | {backend} | {kind_of(per_size)} | {v.wins} / {v.sizes} | "
                f"{_fmt_ratio(v.worst_ratio)} to {_fmt_ratio(v.best_ratio)} | "
                f"{', '.join(v.memory_failures) or '-'} | {', '.join(v.other_failures) or '-'} | "
                f"{'rule met' if v.passes else 'keep current'} |"
            )
        for backend, per_size in by_backend.items():
            if all(r["status"] in ABSENT for r in per_size.values()):
                continue
            cells = []
            for size in sizes:
                r = per_size.get(size)
                if r is None:
                    cells.append("")
                elif r["status"] == "ok":
                    cells.append(f"{_median(r):.3g}")
                else:
                    cells.append(r["status"])
            mark = " (current)" if backend == current else ""
            medians.append(
                f"| {metric} | {backend}{mark} | " + " | ".join(cells) + " |"
            )
    lines += [
        "",
        "### Median time per call (ms)",
        "",
        "| metric | backend | " + " | ".join(sizes) + " |",
        "|---|---|" + "---|" * len(sizes),
        *medians,
        "",
    ]
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "csv", nargs="+", type=Path, help="result files of backend_speed.py"
    )
    parser.add_argument("--ratio", type=float, default=1.2, help="required speed ratio")
    args = parser.parse_args(argv)
    print("\n".join(report(path, args.ratio) for path in args.csv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
