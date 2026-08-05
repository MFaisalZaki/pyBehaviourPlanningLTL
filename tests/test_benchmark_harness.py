"""The ltlbench harness, end to end over the toy track: generate a sweep, solve
its pairs in-process, analyze the results. No scheduler, no pddlgym — the same
role aspbench's PDDL-fixture smoke test plays over there."""

import csv
import json
import os
import sys
from argparse import Namespace
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "benchmarks"))

from ltlbench import analyzer, generator, runner  # noqa: E402
from ltlbench.config import Experiment, write_default_experiment  # noqa: E402
from ltlbench.tasks import Task, discover  # noqa: E402


@pytest.fixture
def experiment_dir(tmp_path):
    exp_dir = tmp_path / "experiment"
    write_default_experiment(str(exp_dir))
    return exp_dir


def generate_toy_sandbox(exp_dir, sandbox_dir):
    args = Namespace(exp_dir=str(exp_dir), sandbox_dir=str(sandbox_dir),
                     tracks=["toy"], envs=None, exclude_envs=None,
                     max_instances_per_domain=None, probe=False,
                     venv_dir=None, apptainer_image=None,
                     skip_existing=False, local_jobs=2)
    assert generator.generate(args) == 0
    return generator.Sandbox(str(sandbox_dir))


def solve_pair(sandbox, planner_cfg_path, task):
    """Run one pair in-process with the runner-side limits disabled: an rlimit or
    alarm armed here would outlive the test and bleed into the rest of the suite."""
    args = Namespace(planner_cfg=str(planner_cfg_path), envname=task.envname,
                     index=task.index, track=task.track, task_id=task.task_id,
                     results_dir=sandbox.planner_results_dir(planner_tag(planner_cfg_path)),
                     errors_dir=sandbox.errors_dir, time_limit=0, memory_limit=0)
    assert runner.solve(args) == 0
    result_file = sandbox.result_file(planner_tag(planner_cfg_path), task.slug)
    with open(result_file) as handle:
        return json.load(handle)


def planner_tag(cfg_path):
    with open(cfg_path) as handle:
        return json.load(handle)["planner-tag"]


def test_default_experiment_lists_the_published_planner_first(experiment_dir):
    experiment = Experiment.load(str(experiment_dir))
    tags = {p.tag for p in experiment.planners}

    assert {"fbi-ltl", "fbi-ltl-naive", "fbi-ltl-dfa", "fbi-ltl-bfws"} <= tags
    published = next(p for p in experiment.planners if p.tag == "fbi-ltl")
    assert published.search_config == {}, "the paper's configuration is the defaults"


def test_generate_writes_the_sandbox_contract(experiment_dir, tmp_path):
    sandbox = generate_toy_sandbox(experiment_dir, tmp_path / "sandbox")

    with open(sandbox.tasks_file) as handle:
        tasks = json.load(handle)
    assert tasks["summary"]["instances_per_track"] == {"toy": 4}

    cmds = sorted(os.listdir(sandbox.cmds_dir))
    assert cmds == ["fbi-ltl-bfws.txt", "fbi-ltl-dfa.txt", "fbi-ltl-naive.txt", "fbi-ltl.txt"]
    for name in cmds:
        lines = (Path(sandbox.cmds_dir) / name).read_text().strip().splitlines()
        assert len(lines) == 4, "one command per toy task"
        assert all("ltlbench.cli solve" in line for line in lines)

    assert os.path.exists(os.path.join(sandbox.slurm_dir, "submit_all.sh"))
    assert os.path.exists(os.path.join(sandbox.root, "run_local.sh"))
    sbatch_files = [n for n in os.listdir(sandbox.slurm_dir) if n.endswith(".sbatch")]
    assert len(sbatch_files) == 4, "one job array per planner"


def test_solve_records_diversity_and_search_effort(experiment_dir, tmp_path):
    sandbox = generate_toy_sandbox(experiment_dir, tmp_path / "sandbox")
    cfg = experiment_dir / "planners" / "fbi-ltl.json"

    result = solve_pair(sandbox, cfg, Task("toy-graph", 0, "toy"))

    assert result["status"] == runner.SOLVED
    assert result["diversity-scores"]["behaviour-count"] == 2, "the two routes"
    assert result["diversity-scores"]["behaviour-diversity-count"] == 2
    assert all(plan["validated"] for plan in result["plans"])
    assert result["search-effort"]["simulator-calls"] > 0
    assert result["search-effort"]["simulator-calls-per-behaviour"] > 0


def test_solve_reports_noplans_for_the_revisit_task_under_defaults(experiment_dir, tmp_path):
    """The known novelty-rule issue, visible through the harness: the default
    configuration finds nothing on toy-revisit, and that is a NOPLANS row."""
    sandbox = generate_toy_sandbox(experiment_dir, tmp_path / "sandbox")

    default = solve_pair(sandbox, experiment_dir / "planners" / "fbi-ltl.json",
                         Task("toy-revisit", 0, "toy"))
    bfws = solve_pair(sandbox, experiment_dir / "planners" / "fbi-ltl-bfws.json",
                      Task("toy-revisit", 0, "toy"))

    assert default["status"] == runner.NOPLANS
    assert bfws["status"] == runner.SOLVED, "BFWS keeps the non-novel revisit"


def test_analyze_builds_the_coverage_table(experiment_dir, tmp_path, capsys):
    sandbox = generate_toy_sandbox(experiment_dir, tmp_path / "sandbox")
    for cfg_name in ("fbi-ltl.json", "fbi-ltl-dfa.json"):
        for envname in ("toy-graph", "toy-three-route"):
            solve_pair(sandbox, experiment_dir / "planners" / cfg_name,
                       Task(envname, 0, "toy"))

    args = Namespace(sandbox_dir=sandbox.root, results_dir=None, output_dir=None,
                     per_domain=True)
    assert analyzer.analyze(args) == 0
    printed = capsys.readouterr().out
    assert "Coverage and diversity" in printed
    assert "Head-to-head" in printed, "two planners ran, so the fair comparison appears"

    with open(os.path.join(sandbox.root, "analysis", "results.csv")) as handle:
        rows = list(csv.DictReader(handle))
    # generate laid out results directories for all 4 planners over 4 toy tasks;
    # the 12 pairs that never ran are MISSING rows, not silent omissions.
    assert len(rows) == 16
    solved = [row for row in rows if row["status"] == "SOLVED"]
    missing = [row for row in rows if row["status"] == "MISSING"]
    assert len(solved) == 4 and len(missing) == 12

    with open(os.path.join(sandbox.root, "analysis", "summary.json")) as handle:
        summary = json.load(handle)
    assert summary["fbi-ltl"]["covered"] == 2
    assert summary["fbi-ltl"]["behaviours"] == 4, "2 behaviours on each of the 2 tasks"
    # The dfa monitor is output-equivalent to the default configuration.
    assert summary["fbi-ltl-dfa"]["behaviours"] == summary["fbi-ltl"]["behaviours"]


def test_catalogue_covers_all_tracks_without_imports():
    tasks = discover()
    tracks = {task.track for task in tasks}
    assert tracks == {"toy", "pddlgym", "planiverse"}
    assert all(task.task_id.endswith(f"p{task.index:02d}") for task in tasks)
