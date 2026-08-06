"""ltlbench harness: config parsing, generation, one in-process solve, analyze/report.

The harness lives in benchmarks/ as its own package; these tests import it by path so
the core suite covers it without a second editable install.
"""

import argparse
import json
import sys
from pathlib import Path

import pytest

BENCHMARKS_DIR = Path(__file__).resolve().parents[1] / "benchmarks"
sys.path.insert(0, str(BENCHMARKS_DIR))

from ltlbench import builtin_envs  # noqa: E402
from ltlbench.analyzer import analyze, is_solved, load_rows  # noqa: E402
from ltlbench.config import Experiment, parse_memory, parse_time, write_default_experiment  # noqa: E402
from ltlbench.generator import Sandbox, generate, slug_of  # noqa: E402
from ltlbench.report import report  # noqa: E402
from ltlbench.runner import solve  # noqa: E402
from ltlbench.tasks import discover  # noqa: E402


class TestConfig:
    @pytest.mark.parametrize(
        "value, seconds",
        [("00:30:00", 1800), ("30m", 1800), ("90s", 90), (120, 120), ("2h", 7200)],
    )
    def test_parse_time(self, value, seconds):
        assert parse_time(value) == seconds

    @pytest.mark.parametrize("value, mib", [("8GB", 8192), ("512MB", 512), (256, 256), ("1G", 1024)])
    def test_parse_memory(self, value, mib):
        assert parse_memory(value) == mib

    def test_default_experiment_round_trips(self, tmp_path):
        write_default_experiment(tmp_path / "exp")
        experiment = Experiment.load(tmp_path / "exp")
        assert experiment.time_limit == 1800
        assert experiment.tracks == ["builtin"]
        assert {p.tag for p in experiment.planners} == {
            "fbi-ltl", "fbi-ltl-naive", "fbi-ltl-bfws", "fbi-ltl-bfws-archive",
        }

    def test_duplicate_planner_tags_rejected(self, tmp_path):
        write_default_experiment(tmp_path / "exp")
        source = tmp_path / "exp" / "planners" / "fbi-ltl.json"
        (tmp_path / "exp" / "planners" / "copy.json").write_text(source.read_text())
        with pytest.raises(ValueError, match="Duplicate planner tags"):
            Experiment.load(tmp_path / "exp")


class TestShippedExperiments:
    def test_default_experiment_search_configs_are_valid(self):
        from behaviour_planning_ltl.bss.search_config import SearchConfig

        experiment = Experiment.load(BENCHMARKS_DIR / "exp-configurations" / "default")
        for planner in experiment.planners:
            SearchConfig.from_dict(planner.search_config)

    def test_ablation_ships_the_five_way_comparison(self):
        """Naive top-k; IW trace-based vs IW DFA-monitored; BFWS without vs with h_B.
        The pairs must stay minimal diffs — that is what makes them ablations."""
        from behaviour_planning_ltl.bss.search_config import SearchConfig

        experiment = Experiment.load(BENCHMARKS_DIR / "exp-configurations" / "ablation")
        by_tag = {p.tag: p for p in experiment.planners}
        assert set(by_tag) == {"naive", "iw-legacy", "iw-dfa", "bfws-plain", "bfws-hb"}

        assert by_tag["naive"].planner == "fbi-ltl-naive", (
            "the naive baseline passes no dimensions to the planner"
        )
        assert by_tag["naive"].search_config == {}, (
            "naive must run the same published search as iw-legacy — only the "
            "dimensions differ, so the pair isolates behaviour forbidding itself"
        )

        assert by_tag["iw-legacy"].search_config == {}
        assert by_tag["iw-dfa"].search_config == {"monitor": "progression"}, (
            "iw-dfa must differ from iw-legacy in the monitor alone"
        )

        plain = by_tag["bfws-plain"].search_config
        with_h = by_tag["bfws-hb"].search_config
        assert {k: v for k, v in plain.items() if k != "heuristic"} == \
               {k: v for k, v in with_h.items() if k != "heuristic"}, (
            "the BFWS pair must differ only in the heuristic"
        )
        assert plain.get("heuristic", "none") == "none"
        assert with_h["heuristic"] == "attract"

        for planner in experiment.planners:
            SearchConfig.from_dict(planner.search_config)


class TestTasksAndBuiltins:
    def test_discover_builtin(self):
        tasks = discover(["builtin"])
        assert {t.domain for t in tasks} == {
            "delivery", "three-route", "many-route", "wide-delivery", "revisit", "fork-join",
        }

    def test_filters(self):
        only = discover(["builtin"], include_domains=["revisit"])
        assert [t.task_id for t in only] == ["builtin:revisit:0"]
        without = discover(["builtin"], exclude_domains=["revisit"])
        assert all(t.domain != "revisit" for t in without)

    def test_every_builtin_env_constructs_with_dimensions(self):
        for domain in ("delivery", "three-route", "many-route", "wide-delivery", "revisit", "fork-join"):
            env = builtin_envs.build(domain)
            dims = builtin_envs.build_dimensions(domain, env)
            state, _ = env.reset()
            assert dims and env.successors(state)

    def test_many_route_separates_naive_from_forbidding_at_benchmark_k(self):
        """The instance exists so the naive row is informative at k=5: top-k fills up
        on five behaviourally identical cost-2 plans; forbidding reaches cost 3."""
        from behaviour_planning_ltl.bss.behaviour_diversity_count import BehaviourDiversityCount
        from behaviour_planning_ltl.fbi.planner import ForbiddenBehaviorLTLPlanner

        naive_env = builtin_envs.build("many-route")
        naive_plans = ForbiddenBehaviorLTLPlanner(naive_env, []).plan(5)
        naive_score = BehaviourDiversityCount(naive_env, naive_plans, builtin_envs.build_dimensions("many-route", naive_env)).count()

        fbi_env = builtin_envs.build("many-route")
        fbi_dims = builtin_envs.build_dimensions("many-route", fbi_env)
        fbi_plans = ForbiddenBehaviorLTLPlanner(fbi_env, fbi_dims).plan(5)
        fbi_score = BehaviourDiversityCount(fbi_env, fbi_plans, fbi_dims).count()

        assert len(naive_plans) == 5 and naive_score == 1
        assert fbi_score == 2


@pytest.fixture
def sweep(tmp_path):
    write_default_experiment(tmp_path / "exp")
    experiment = Experiment.load(tmp_path / "exp")
    sandbox = Sandbox(tmp_path / "sandbox")
    tasks = discover(["builtin"], include_domains=["delivery", "revisit"])
    pairs = generate(experiment, tasks, sandbox)
    return experiment, sandbox, tasks, pairs


class TestGenerator:
    def test_generates_one_command_per_pair(self, sweep):
        experiment, sandbox, tasks, pairs = sweep
        assert len(pairs) == len(experiment.planners) * len(tasks)
        manifest = json.loads(sandbox.tasks_json.read_text())
        assert manifest["summary"]["pairs"] == len(pairs)
        for planner in experiment.planners:
            lines = (sandbox.cmds_dir / f"{planner.tag}.txt").read_text().strip().splitlines()
            assert len(lines) == len(tasks)
            assert all("ltlbench solve" in line for line in lines)
        assert (sandbox.root / "run_local.sh").exists()
        assert list(sandbox.slurm_dir.glob("*.sbatch"))

    def test_missing_and_killed_are_synthesized(self, sweep):
        experiment, sandbox, tasks, pairs = sweep
        first = pairs[0]
        sandbox.running_marker(first["planner"], first["task"]["task-id"]).write_text("1234")
        rows = load_rows(sandbox)
        statuses = {(r["planner"], r["task_id"]): r["status"] for r in rows}
        assert statuses[(first["planner"], first["task"]["task-id"])] == "KILLED"
        assert set(statuses.values()) <= {"KILLED", "MISSING"}
        assert not any(is_solved(r) for r in rows)


class TestSolveAnalyzeReport:
    def solve_pair(self, experiment, sandbox, planner_tag, task_id):
        planner = next(p for p in experiment.planners if p.tag == planner_tag)
        args = argparse.Namespace(
            planner_cfg=planner.path,
            task_id=task_id,
            results_dir=str(sandbox.results_dir(planner.tag)),
            errors_dir=str(sandbox.errors_dir),
            time_limit=60,
            memory_limit=2048,
            skip_existing=False,
        )
        assert solve(args) == 0
        return json.loads(sandbox.result_path(planner.tag, task_id).read_text())

    def test_end_to_end_on_builtin_pairs(self, sweep, capsys):
        experiment, sandbox, tasks, pairs = sweep

        solved = self.solve_pair(experiment, sandbox, "fbi-ltl", "builtin:delivery:0")
        assert solved["status"] == "SOLVED"
        assert solved["metrics"]["behaviour-count"] == 2
        assert solved["metrics"]["simulator-calls"] > 0

        # The published planner cannot solve revisit; BFWS can — the harness records
        # the separation the flags were built to measure.
        unsolved = self.solve_pair(experiment, sandbox, "fbi-ltl", "builtin:revisit:0")
        assert unsolved["status"] == "UNSOLVABLE"
        recovered = self.solve_pair(experiment, sandbox, "fbi-ltl-bfws", "builtin:revisit:0")
        assert recovered["status"] == "SOLVED"

        analysis_dir = analyze(sandbox.root, per_domain=True)
        summary = json.loads((analysis_dir / "summary.json").read_text())
        assert summary["planners"]["fbi-ltl"]["overall"]["mean-solve-seconds"] is not None
        assert summary["planners"]["fbi-ltl"]["overall"]["solved"] == 1
        assert summary["planners"]["fbi-ltl-bfws"]["overall"]["solved"] == 1
        assert summary["planners"]["fbi-ltl"]["overall"]["statuses"]["UNSOLVABLE"] == 1
        # Pairs the sweep listed but nobody ran are counted, never silently dropped.
        assert summary["planners"]["fbi-ltl-naive"]["overall"]["statuses"]["MISSING"] == 2

        report_dir = report(sandbox.root)
        payload = json.loads((report_dir / "report.json").read_text())
        assert payload["diversity-scores"]["fbi-ltl-bfws"]["builtin"] > 0
        assert (report_dir / "coverage.tex").read_text().startswith("% ")

    def test_skip_existing(self, sweep, capsys):
        experiment, sandbox, tasks, pairs = sweep
        self.solve_pair(experiment, sandbox, "fbi-ltl", "builtin:delivery:0")
        planner = next(p for p in experiment.planners if p.tag == "fbi-ltl")
        args = argparse.Namespace(
            planner_cfg=planner.path,
            task_id="builtin:delivery:0",
            results_dir=str(sandbox.results_dir("fbi-ltl")),
            errors_dir=str(sandbox.errors_dir),
            time_limit=60,
            memory_limit=2048,
            skip_existing=True,
        )
        assert solve(args) == 0
        assert "skip (exists)" in capsys.readouterr().out


def test_slug_is_filesystem_safe():
    assert slug_of("builtin:fork-join:0") == "builtin_fork-join_0"
