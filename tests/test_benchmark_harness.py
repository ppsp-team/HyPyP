"""Tests of the backend speed harness in ``benchmarks/`` (issue #311).

The decision rule is tested on hand-written rows; the harness itself runs
once on its tiny grid with numpy (and numba when installed), which checks
the worker, the CSV and the JSON record end to end.
"""

import csv
import json
import sys
from pathlib import Path

import pytest

BENCHMARKS = Path(__file__).resolve().parents[1] / "benchmarks"


@pytest.fixture(scope="module")
def harness():
    # The worker process is started with "spawn" and imports the harness by
    # its module name, so the folder must be on sys.path, which spawn passes on.
    sys.path.insert(0, str(BENCHMARKS))
    try:
        import backend_speed
        import compare_auto_priority

        yield backend_speed, compare_auto_priority
    finally:
        sys.path.remove(str(BENCHMARKS))


def rows(spec: dict) -> dict:
    """``{size: (status, median_ms)}`` to CSV-like rows."""
    return {
        size: {"status": status, "median_ms": "" if median is None else str(median)}
        for size, (status, median) in spec.items()
    }


def test_rule_met_on_a_strict_majority(harness):
    _, compare = harness
    current = rows({s: ("ok", 12.0) for s in "abcde"})
    # 1.5 times faster on three sizes of five, slower on two.
    challenger = rows(
        {
            "a": ("ok", 8.0),
            "b": ("ok", 8.0),
            "c": ("ok", 8.0),
            "d": ("ok", 20.0),
            "e": ("ok", 20.0),
        }
    )
    verdict = compare.apply_rule(current, challenger, "x")
    assert (verdict.wins, verdict.sizes, verdict.passes) == (3, 5, True)


def test_rule_not_met_on_half_of_the_sizes(harness):
    _, compare = harness
    current = rows({s: ("ok", 12.0) for s in "abcd"})
    challenger = rows(
        {"a": ("ok", 8.0), "b": ("ok", 8.0), "c": ("ok", 12.0), "d": ("ok", 12.0)}
    )
    verdict = compare.apply_rule(current, challenger, "x")
    assert (verdict.wins, verdict.sizes, verdict.passes) == (2, 4, False)


def test_rule_ratio_is_inclusive_and_below_it_does_not_count(harness):
    _, compare = harness
    current = rows({"a": ("ok", 12.0), "b": ("ok", 12.0)})
    at = rows({"a": ("ok", 10.0), "b": ("ok", 10.0)})  # exactly 1.2
    below = rows({"a": ("ok", 10.5), "b": ("ok", 10.5)})  # 1.14
    assert compare.apply_rule(current, at, "x").passes
    assert not compare.apply_rule(current, below, "x").passes


def test_rule_memory_failure_where_current_ran_disqualifies(harness):
    _, compare = harness
    current = rows({s: ("ok", 12.0) for s in "abc"})
    challenger = rows({"a": ("ok", 1.0), "b": ("ok", 1.0), "c": ("gpu-memory", None)})
    verdict = compare.apply_rule(current, challenger, "x")
    assert verdict.memory_failures == ("c",)
    assert not verdict.passes


def test_rule_counts_a_size_only_the_challenger_ran(harness):
    _, compare = harness
    current = rows({"a": ("ok", 12.0), "b": ("ok", 12.0), "c": ("host-memory", None)})
    challenger = rows({"a": ("ok", 12.0), "b": ("ok", 6.0), "c": ("ok", 30.0)})
    verdict = compare.apply_rule(current, challenger, "x")
    # b is won on speed, c because only the challenger ran there.
    assert (verdict.wins, verdict.sizes, verdict.passes) == (2, 3, True)


def test_rule_memory_failure_where_current_also_failed_is_not_held_against(harness):
    _, compare = harness
    current = rows({"a": ("ok", 12.0), "b": ("ok", 12.0), "c": ("host-memory", None)})
    challenger = rows({"a": ("ok", 6.0), "b": ("ok", 6.0), "c": ("host-memory", None)})
    verdict = compare.apply_rule(current, challenger, "x")
    assert verdict.memory_failures == ()
    assert (verdict.wins, verdict.sizes, verdict.passes) == (2, 2, True)


def test_rule_timeout_is_not_a_win(harness):
    _, compare = harness
    current = rows({s: ("ok", 12.0) for s in "abc"})
    challenger = rows(
        {"a": ("ok", 6.0), "b": ("timeout", None), "c": ("not-run", None)}
    )
    verdict = compare.apply_rule(current, challenger, "x")
    assert (verdict.wins, verdict.sizes, verdict.passes) == (1, 3, False)


def test_current_choice_follows_the_table_and_the_machine(harness):
    _, compare = harness
    table = {"pli": {"mps": ["metal", "torch"], "cuda": ["cuda_kernel", "torch"]}}
    by_backend = {
        "metal": {"a": {"status": "unavailable"}},
        "torch": {"a": {"status": "ok"}},
        "numba": {"a": {"status": "ok"}},
    }
    assert compare.current_choice("pli", "mps", table, by_backend) == "torch"
    assert compare.current_choice("pli", "cpu", table, by_backend) == "numba"
    assert (
        compare.current_choice("pli", "cpu", table, {"numpy": {"a": {"status": "ok"}}})
        == "numpy"
    )


def test_make_signal_is_seeded_and_shaped(harness):
    speed, _ = harness
    a = speed.make_signal(2, 8, 3, 16, seed=1)
    b = speed.make_signal(2, 8, 3, 16, seed=1)
    assert a.shape == (2, 2, 4, 3, 16)
    assert (a == b).all()


def test_harness_runs_end_to_end(harness, tmp_path):
    speed, compare = harness
    backends = ["numpy", "numba", "metal"]
    code = speed.main(
        [
            "--label",
            "smoke",
            "--quick",
            "--sizes",
            "q-ch8",
            "--metrics",
            "plv",
            "pli",
            "--backends",
            *backends,
            "--out",
            str(tmp_path),
        ]
    )
    assert code == 0
    with (tmp_path / "smoke.csv").open() as handle:
        table = list(csv.DictReader(handle))
    record = json.loads((tmp_path / "smoke.json").read_text())
    assert record["platform"] in {"mps", "cuda", "cpu"}
    assert {(r["metric"], r["backend"]) for r in table} == {
        (m, b) for m in ("plv", "pli") for b in backends
    }
    by_key = {(r["metric"], r["backend"]): r for r in table}
    # numpy always runs and is the reference of the others.
    for metric in ("plv", "pli"):
        row = by_key[(metric, "numpy")]
        assert row["status"] == "ok"
        assert int(row["n_calls"]) >= speed.MIN_CALLS
        assert float(row["q1_ms"]) <= float(row["median_ms"]) <= float(row["q3_ms"])
    # PLV has no Metal kernel: not attempted, whatever the machine.
    assert by_key[("plv", "metal")]["status"] == "not-implemented"
    numba_row = by_key[("pli", "numba")]
    if numba_row["status"] == "ok":
        assert numba_row["reference"] == "numpy"
        assert float(numba_row["max_abs_diff"]) < 1e-12
    else:
        assert numba_row["status"] == "unavailable"
    # The report reads what the harness wrote.
    assert "| pli |" in compare.report(tmp_path / "smoke.csv", 1.2)
