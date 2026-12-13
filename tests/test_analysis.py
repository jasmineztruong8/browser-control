"""The analysis script must reproduce the published numbers from the committed result files."""

import importlib.util
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "analyze_results.py"
_spec = importlib.util.spec_from_file_location("analyze_results", SCRIPT)
analyze = importlib.util.module_from_spec(_spec)
sys.modules["analyze_results"] = analyze
_spec.loader.exec_module(analyze)

ROWS = analyze.load_test_results(analyze.DEFAULT_RESULTS / "test_results.csv")


def successes(condition):
    return sum(r.success[condition] for r in ROWS)


def test_test_set_size_and_families():
    assert len(ROWS) == 47
    counts = {f: sum(r.family == f for r in ROWS) for f in analyze.FAMILIES.values()}
    assert counts == {"add_to_cart": 18, "update_quantity": 18, "remove_item": 9, "swap_item": 2}


@pytest.mark.parametrize(
    "condition, expected",
    [("base", 1), ("sft_v1", 19), ("rloo", 27), ("grpo_binary", 25), ("grpo_subgoal", 29)],
)
def test_headline_test_success_matches_readme(condition, expected):
    assert successes(condition) == expected


def test_groups_with_reward_variance_match_summary():
    expected = {"rloo": (57, 216), "grpo_binary": (59, 224), "grpo_subgoal": (86, 236)}
    for condition, (signal, groups) in expected.items():
        train = [
            m
            for m in analyze.load_metrics(analyze.DEFAULT_RESULTS, condition)
            if m["type"] == "train"
        ]
        assert sum(m["groups_with_signal"] for m in train) == signal
        assert sum(m["groups"] for m in train) == groups


def test_wilson_interval():
    lo, hi = analyze.wilson_interval(29, 47)
    assert lo < 29 / 47 < hi
    assert lo == pytest.approx(0.4744, abs=1e-3)
    assert hi == pytest.approx(0.7421, abs=1e-3)
    assert analyze.wilson_interval(0, 0) == (0.0, 0.0)
    assert analyze.wilson_interval(0, 10)[0] == 0.0
    assert analyze.wilson_interval(10, 10)[1] == pytest.approx(1.0)


def test_mcnemar_exact():
    assert analyze.mcnemar_exact(0, 0) == 1.0
    assert analyze.mcnemar_exact(3, 3) == 1.0
    assert analyze.mcnemar_exact(0, 6) == pytest.approx(2 / 64)
    assert analyze.mcnemar_exact(2, 10) == analyze.mcnemar_exact(10, 2)


def test_report_builds_and_cli_handles_missing_dir(tmp_path, capsys):
    report = analyze.build_report(analyze.DEFAULT_RESULTS)
    assert "29/47 (62%)" in report
    assert analyze.main(["--results", str(tmp_path)]) == 1
    assert "missing" in capsys.readouterr().err
