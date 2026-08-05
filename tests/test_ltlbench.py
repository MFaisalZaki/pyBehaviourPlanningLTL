"""The benchmark harness, end to end over the dependency-free toy environments.

ltlbench mirrors ASPPlanners' aspbench: init/discover/generate/solve/analyze, slurm job
arrays over command files, one JSON result per (planner, task) pair, MISSING counted
against tasks.json. Everything here runs without pddlgym: the runner takes an injectable
environment builder precisely so the harness logic is testable on the toy simulators.
"""

import json
import os
import sys
import types
from pathlib import Path

import pytest

BENCHMARKS_DIR = Path(__file__).resolve().parents[1] / "benchmarks"
sys.path.insert(0, str(BENCHMARKS_DIR))

from ltlbench import analyzer, cli, runner  # noqa: E402
from ltlbench.config import (  # noqa: E402
    format_slurm_time,
    load_experiment,
    parse_memory_limit,
    parse_time_limit,
    write_default_experiment,
)
from ltlbench.tasks import Task, select_tasks  # noqa: E402

from conftest import GraphEnv, RouteTreeSearch, UnsolvableEnv  # noqa: E402

from behaviour_planning_ltl.bss.features.cost_bound import CostBoundTreeSearch  # noqa: E402


# --- config -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "value, seconds",
    [("30m", 1800), ("00:30:00", 1800), (1800, 1800), ("2h", 7200), ("90s", 90), ("45", 45)],
)
def test_time_limits_accept_the_aspbench_spellings(value, seconds):
    assert parse_time_limit(value) == seconds


@pytest.mark.parametrize(
    "value, mb", [("8GB", 8192), ("512MB", 512), (8192, 8192), ("2g", 2048)]
)
def test_memory_limits_accept_the_aspbench_spellings(value, mb):
    assert parse_memory_limit(value) == mb


def test_slurm_time_formatting():
    assert format_slurm_time(2100) == "00:35:00"


def test_init_writes_a_loadable_experiment(tmp_path):
    exp_dir = tmp_path / "exp"
    write_default_experiment(str(exp_dir), time_limit="10m", memory_limit="2GB")

    experiment = load_experiment(str(exp_dir))
    assert experiment.time_limit_seconds == 600
    assert experiment.memory_limit_mb == 2048
    assert experiment.slurm_time_seconds == 600 + 300, "scheduler gets the headroom"
    tags = {p["planner-tag"] for p in experiment.planners}
    assert tags == {"fbi-ltl", "fbi-ltl-naive", "fbi-ltl-dfa", "fbi-ltl-bfws"}


def test_init_never_overwrites_local_edits(tmp_path):
    exp_dir = tmp_path / "exp"
    write_default_experiment(str(exp_dir))
    custom = exp_dir / "planners" / "fbi-ltl.json"
    custom.write_text('{"planner-tag": "mine", "planner": "fbi-ltl", "k": 9}\n')

    write_default_experiment(str(exp_dir))

    assert json.loads(custom.read_text())["k"] == 9


def test_default_planner_set_is_the_flag_ablation(tmp_path):
    """The starter planners are exactly the study the flags exist for, and their
    search-configurations must construct (typos here would fail every sweep)."""
    from behaviour_planning_ltl.bss.search_configuration import SearchConfiguration

    exp_dir = tmp_path / "exp"
    write_default_experiment(str(exp_dir))
    for planner in load_experiment(str(exp_dir)).planners:
        SearchConfiguration(**planner.get("search-configuration", {}))


# --- task selection ----------------------------------------------------------------------


def toy_tasks():
    return [Task(suite="toy", env=name, index=i) for name in ("A", "B") for i in range(10)]


def test_selection_caps_instances_per_env():
    chosen = select_tasks(toy_tasks(), {"max-instances-per-env": 3, "selection": "first"})
    assert len(chosen) == 6
    assert [t.index for t in chosen if t.env == "A"] == [0, 1, 2]


def test_selection_even_spreads_across_the_range():
    chosen = select_tasks(toy_tasks(), {"max-instances-per-env": 3, "selection": "even"})
    # 0/4/9 rather than 0/5/9: Python rounds 4.5 to the even side, and either is a
    # legitimate even spread — what matters is ends included, middle covered.
    assert [t.index for t in chosen if t.env == "A"] == [0, 4, 9]


def test_selection_filters_by_glob():
    chosen = select_tasks(toy_tasks(), {"include-envs": ["A*"], "max-instances-per-env": 0})
    assert {t.env for t in chosen} == {"A"}
    chosen = select_tasks(toy_tasks(), {"exclude-envs": ["A*"], "max-instances-per-env": 0})
    assert {t.env for t in chosen} == {"B"}


# --- generate ---------------------------------------------------------------------------


def generate_sandbox(tmp_path, tasks):
    exp_dir = tmp_path / "exp"
    write_default_experiment(str(exp_dir))
    task_list = tmp_path / "tasks-in.json"
    task_list.write_text(json.dumps([t.to_dict() for t in tasks]))
    sandbox = tmp_path / "sandbox"
    code = cli.main([
        "generate", "--exp-dir", str(exp_dir), "--sandbox-dir", str(sandbox),
        "--task-list", str(task_list),
    ])
    assert code == 0
    return sandbox


def test_generate_writes_commands_arrays_and_the_task_list(tmp_path):
    tasks = [Task("toy", "GraphEnv", 0), Task("toy", "GraphEnv", 1)]
    sandbox = generate_sandbox(tmp_path, tasks)

    recorded = json.loads((sandbox / "tasks.json").read_text())
    assert len(recorded) == 2, "tasks.json is the coverage denominator"

    for tag in ("fbi-ltl", "fbi-ltl-naive", "fbi-ltl-dfa", "fbi-ltl-bfws"):
        lines = (sandbox / "cmds" / f"{tag}.txt").read_text().strip().splitlines()
        assert len(lines) == 2
        assert "solve" in lines[0] and "--task-id toy__GraphEnv__0" in lines[0]
        sbatch = (sandbox / "slurm" / f"ltlbench-{tag}.sbatch").read_text()
        assert "#SBATCH --array=0-1%50" in sbatch
        assert "#SBATCH --time=00:35:00" in sbatch, "task limit plus headroom"
        assert "#SBATCH --mem=9216M" in sbatch

    submit = (sandbox / "slurm" / "submit_all.sh").read_text()
    assert submit.count("sbatch ") == 4
    assert (sandbox / "run_local.sh").exists()


def test_generate_skip_existing_resumes_a_sweep(tmp_path):
    tasks = [Task("toy", "GraphEnv", 0), Task("toy", "GraphEnv", 1)]
    sandbox = generate_sandbox(tmp_path, tasks)
    done = sandbox / "results" / "fbi-ltl" / "toy__GraphEnv__0.json"
    done.parent.mkdir(parents=True)
    done.write_text("{}")

    code = cli.main([
        "generate", "--exp-dir", str(tmp_path / "exp"), "--sandbox-dir", str(sandbox),
        "--task-list", str(tmp_path / "tasks-in.json"), "--skip-existing",
    ])
    assert code == 0
    lines = (sandbox / "cmds" / "fbi-ltl.txt").read_text().strip().splitlines()
    assert len(lines) == 1 and "toy__GraphEnv__1" in lines[0]


# --- solve ------------------------------------------------------------------------------


def build_toy(suite, env_name, index, dimension_names):
    env = {"GraphEnv": GraphEnv, "UnsolvableEnv": UnsolvableEnv}[env_name]()
    return env, [RouteTreeSearch({"env": env}), CostBoundTreeSearch({"env": env})]


def solve_args(tmp_path, planner_cfg, env_name, index=0):
    return types.SimpleNamespace(
        planner_cfg=str(planner_cfg),
        suite="toy", env=env_name, index=index,
        task_id=f"toy__{env_name}__{index}",
        results_dir=str(tmp_path / "results" / "tag"),
        errors_dir=str(tmp_path / "errors"),
        time_limit=60, memory_limit=0,
    )


def planner_cfg_file(tmp_path, **overrides):
    cfg = {"planner-tag": "toy-fbi", "planner": "fbi-ltl", "k": 5,
           "dimensions": [], "search-configuration": {}}
    cfg.update(overrides)
    path = tmp_path / "planner.json"
    path.write_text(json.dumps(cfg))
    return path


def read_result(args):
    path = Path(args.results_dir) / f"{args.task_id}.json"
    assert path.exists(), "solve always writes a result file"
    assert not (Path(args.results_dir) / f"{args.task_id}.running").exists(), (
        "the marker is removed once the result exists"
    )
    return json.loads(path.read_text())


def test_solve_records_a_solved_run_with_diversity_metrics(tmp_path):
    args = solve_args(tmp_path, planner_cfg_file(tmp_path), "GraphEnv")
    assert runner.solve_pair(args, build_environment=build_toy) == 0
    result = read_result(args)

    assert result["status"] == "SOLVED"
    assert result["metrics"]["plans-found"] == 2
    assert result["metrics"]["behaviour-diversity-count"] == 2
    assert result["metrics"]["simulator-calls"] > 0
    assert result["metrics"]["simulator-calls-per-behaviour"] > 0
    assert result["metrics"]["plans-per-budget"]["plans"][-1] == 2
    assert all("behaviour" in plan and plan["actions"] for plan in result["plans"])


def test_solve_reports_no_plans_for_an_unsolvable_task(tmp_path):
    args = solve_args(tmp_path, planner_cfg_file(tmp_path), "UnsolvableEnv")
    runner.solve_pair(args, build_environment=build_toy)

    assert read_result(args)["status"] == "NO_PLANS"


def test_solve_reports_error_and_dumps_the_traceback(tmp_path):
    def broken(suite, env_name, index, dims):
        raise RuntimeError("the simulator exploded")

    args = solve_args(tmp_path, planner_cfg_file(tmp_path), "GraphEnv")
    runner.solve_pair(args, build_environment=broken)
    result = read_result(args)

    assert result["status"] == "ERROR"
    assert result["error"]["message"] == "the simulator exploded"
    tracebacks = list((tmp_path / "errors").iterdir())
    assert len(tracebacks) == 1 and "RuntimeError" in tracebacks[0].read_text()


def test_solve_timeout_still_reports_the_plans_found_so_far(tmp_path):
    """FBI keeps plan_set across the TimeoutError, and the harness must not lose it."""

    class OneBehaviourThenHang(GraphEnv):
        pass

    def build(suite, env_name, index, dims):
        env = OneBehaviourThenHang()
        return env, [RouteTreeSearch({"env": env}), CostBoundTreeSearch({"env": env})]

    import behaviour_planning_ltl.fbi.planner as planner_module

    class ImpatientPlanner(planner_module.ForbiddenBehaviorLTLPlanner):
        def plan(self, k):
            super().plan(1)  # find one behaviour, then pretend the clock ran out
            raise TimeoutError("budget exhausted")

    args = solve_args(tmp_path, planner_cfg_file(tmp_path), "GraphEnv")
    original = planner_module.ForbiddenBehaviorLTLPlanner
    planner_module.ForbiddenBehaviorLTLPlanner = ImpatientPlanner
    try:
        runner.solve_pair(args, build_environment=build)
    finally:
        planner_module.ForbiddenBehaviorLTLPlanner = original
    result = read_result(args)

    assert result["status"] == "TIMEOUT"
    assert result["metrics"]["plans-found"] == 1, "found-so-far survives the raise"


def test_solve_configures_the_search_from_the_planner_file(tmp_path):
    cfg = planner_cfg_file(
        tmp_path,
        **{"search-configuration": {"search": "bfws", "heuristic": "hb-attract"}},
    )
    args = solve_args(tmp_path, cfg, "GraphEnv")
    runner.solve_pair(args, build_environment=build_toy)
    result = read_result(args)

    assert result["status"] == "SOLVED"
    assert result["planner"]["search-configuration"]["search"] == "bfws"


# --- analyze ----------------------------------------------------------------------------


def test_analyze_counts_missing_and_killed_against_the_task_list(tmp_path, capsys):
    sandbox = tmp_path / "sandbox"
    (sandbox / "results" / "toy-fbi").mkdir(parents=True)
    (sandbox / "tasks.json").write_text(json.dumps([
        {"suite": "toy", "env": "GraphEnv", "index": 0},
        {"suite": "toy", "env": "GraphEnv", "index": 1},
        {"suite": "toy", "env": "GraphEnv", "index": 2},
    ]))

    args = solve_args(tmp_path, planner_cfg_file(tmp_path, **{"planner-tag": "toy-fbi"}), "GraphEnv")
    args.results_dir = str(sandbox / "results" / "toy-fbi")
    runner.solve_pair(args, build_environment=build_toy)
    # index 1 was killed mid-run: only its marker remains; index 2 never ran.
    marker = sandbox / "results" / "toy-fbi" / "toy__GraphEnv__1.running"
    marker.write_text(json.dumps({
        "task": {"suite": "toy", "env": "GraphEnv", "index": 1},
        "planner": "toy-fbi", "run": {},
    }))

    code = analyzer.analyze(types.SimpleNamespace(
        sandbox_dir=str(sandbox), results_dir=None, output_dir=None, per_env=True))
    assert code == 0
    capsys.readouterr()

    summary = json.loads((sandbox / "analysis" / "summary.json").read_text())
    stats = summary["planners"]["toy-fbi"]
    assert stats["attempted"] == 3, "the tasks.json denominator, not the file count"
    assert stats["statuses"] == {"SOLVED": 1, "KILLED": 1, "MISSING": 1}
    assert stats["coverage"] == 1
    assert stats["mean-simulator-calls-per-behaviour"] > 0
    assert stats["mean-plans-per-budget"]["plans"][-1] == 2.0

    rows = (sandbox / "analysis" / "results.csv").read_text().strip().splitlines()
    assert len(rows) == 1 + 3
