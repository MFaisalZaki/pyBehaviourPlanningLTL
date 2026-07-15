"""The example scripts are referenced throughout docs/, so keep them runnable."""

import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


def run_example(name):
    return subprocess.run(
        [sys.executable, str(REPO_ROOT / "examples" / name)],
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
    )


def test_custom_simulator_example_runs_and_reports_two_behaviours():
    result = run_example("custom_simulator.py")

    assert result.returncode == 0, result.stderr
    assert "found 2 plans / 2 behaviours" in result.stdout
    assert "move(b1) -> move(depot)" in result.stdout
    assert "move(a1) -> move(a2) -> move(depot)" in result.stdout


@pytest.mark.integration
def test_quickstart_example_runs_and_reports_its_diversity_count():
    pytest.importorskip("pddlgym", reason="needs pddlgym")
    pytest.importorskip("planiverse", reason="needs planiverse")

    result = run_example("quickstart.py")

    assert result.returncode == 0, result.stderr
    assert "returned 2 plans" in result.stdout
    assert "behaviour diversity count: 2" in result.stdout
