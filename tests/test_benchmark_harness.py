"""ltlbench harness: config parsing, generation, one in-process solve, analyze/report.

The harness lives in benchmarks/ as its own package; these tests import it by path so
the core suite covers it without a second editable install.
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import pytest

BENCHMARKS_DIR = Path(__file__).resolve().parents[1] / "benchmarks"
sys.path.insert(0, str(BENCHMARKS_DIR))

from ltlbench import builtin_envs  # noqa: E402
from ltlbench.analyzer import analyze, is_solved, load_rows  # noqa: E402
from ltlbench.config import (  # noqa: E402
    ALL_CONFIGURATIONS, Experiment, parse_memory, parse_time, write_default_experiment,
)
from ltlbench.generator import Sandbox, generate, slug_of  # noqa: E402
from ltlbench.report import report  # noqa: E402
from ltlbench.runner import solve  # noqa: E402
from ltlbench.tasks import discover, load_catalog  # noqa: E402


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
        assert experiment.tracks == ["builtin", "pddlgym", "planiverse"]
        assert experiment.max_instances_per_domain == 0
        assert {p.tag for p in experiment.planners} == {
            "fbi-ltl", "fbi-ltl-naive", "fbi-ltl-bfws", "fbi-ltl-bfws-archive",
        }

    def test_all_matrix_round_trips(self, tmp_path):
        write_default_experiment(tmp_path / "exp", matrix="all")
        experiment = Experiment.load(tmp_path / "exp")
        assert {p.tag for p in experiment.planners} == set(ALL_CONFIGURATIONS)

    def test_unknown_matrix_rejected(self, tmp_path):
        with pytest.raises(ValueError, match="unknown matrix"):
            write_default_experiment(tmp_path / "exp", matrix="nope")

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

    def test_all_configurations_ships_every_search(self):
        """The full matrix: IW over (old/new novelty rule) x (LTL/DFA behaviours), BFWS
        without/with h_B, and the naive counterpart of each search. Each comparison is a
        one-field diff — that is what makes the columns attributable to the axis."""
        from dataclasses import fields

        from behaviour_planning_ltl.bss.search_config import SearchConfig

        experiment = Experiment.load(BENCHMARKS_DIR / "exp-configurations" / "all-configurations")
        by_tag = {p.tag: p.search_config for p in experiment.planners}
        assert {"iw-old-ltl", "iw-old-dfa", "iw-new-ltl", "iw-new-dfa",
                "bfws-plain", "bfws-hb", "naive-iw", "naive-bfws"} <= set(by_tag)

        # The IW square: two axes, four corners, every corner an IW search.
        for novelty in ("legacy", "standard"):
            for monitor in ("trace", "progression"):
                tag = f"iw-{'old' if novelty == 'legacy' else 'new'}-{'ltl' if monitor == 'trace' else 'dfa'}"
                config = SearchConfig.from_dict(by_tag[tag])
                assert (config.planner, config.novelty_rule, config.monitor) == ("iw", novelty, monitor)

        # Each edge of the square differs in exactly one resolved field, so a column that
        # moves along it moves because of that field.
        def differing_fields(a, b):
            first, second = SearchConfig.from_dict(by_tag[a]), SearchConfig.from_dict(by_tag[b])
            return {f.name for f in fields(SearchConfig)
                    if getattr(first, f.name) != getattr(second, f.name)}

        assert differing_fields("iw-old-ltl", "iw-old-dfa") == {"monitor"}
        assert differing_fields("iw-new-ltl", "iw-new-dfa") == {"monitor"}
        assert differing_fields("iw-old-ltl", "iw-new-ltl") == {"novelty_rule"}
        assert differing_fields("iw-old-dfa", "iw-new-dfa") == {"novelty_rule"}
        assert differing_fields("bfws-plain", "bfws-hb") == {"heuristic"}

        # iw-old-ltl is the published planner: no flag set at all.
        assert SearchConfig.from_dict(by_tag["iw-old-ltl"]).is_legacy

        # BFWS is DFA-monitored by construction, so its axis is h_B alone.
        plain, with_h = by_tag["bfws-plain"], by_tag["bfws-hb"]
        assert {k: v for k, v in plain.items() if k != "heuristic"} == \
               {k: v for k, v in with_h.items() if k != "heuristic"}
        assert plain.get("heuristic", "none") == "none" and with_h["heuristic"] == "attract"
        assert SearchConfig.from_dict(plain).monitor == "progression"

        # The naive rows run the same search as their non-naive counterpart; only the
        # dimensions handed to the planner differ, which is what isolates forbidding.
        for naive, real in (("naive-iw", "iw-old-ltl"), ("naive-bfws", "bfws-plain")):
            entry = next(p for p in experiment.planners if p.tag == naive)
            assert entry.planner == "fbi-ltl-naive"
            assert SearchConfig.from_dict(by_tag[naive]).planner == \
                   SearchConfig.from_dict(by_tag[real]).planner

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


class TestCatalog:
    """The instance counts are discovered from the installed environments (`ltlbench
    catalog --refresh`), not hand-listed. These pin the shape and the arithmetic, since
    a catalog that silently under-counts produces a sweep that looks complete and is not."""

    def test_every_domain_expands_to_its_full_instance_range(self):
        catalog = load_catalog()
        for track, domains in catalog.items():
            tasks = discover([track])
            assert len(tasks) == sum(domains.values()), track
            for domain, count in domains.items():
                got = sorted(int(t.instance) for t in tasks if t.domain == domain)
                assert got == list(range(count)), f"{track}:{domain}"

    def test_zero_instance_domains_contribute_nothing(self):
        """pddlgym registers three Manyblocks* domains with no problem files; an
        instance 0 for them would be a guaranteed ERROR row in every sweep."""
        catalog = load_catalog()
        empty = [d for d, count in catalog["pddlgym"].items() if count == 0]
        assert empty, "expected pddlgym to still have problem-less domains"
        tasks = {t.domain for t in discover(["pddlgym"])}
        assert not (set(empty) & tasks)

    def test_the_shipped_experiments_sweep_every_instance_by_default(self):
        """The default is the whole benchmark, not a corner of it: all three tracks, no
        per-domain cap. A default that quietly covered six toy simulators is how numbers
        get quoted from a sweep that never ran the paper's domains."""
        catalog = load_catalog()
        everything = sum(sum(domains.values()) for domains in catalog.values())
        for name in ("all-configurations", "default", "ablation"):
            experiment = Experiment.load(BENCHMARKS_DIR / "exp-configurations" / name)
            assert experiment.tracks == ["builtin", "pddlgym", "planiverse"], name
            assert experiment.max_instances_per_domain == 0, name
            assert not experiment.include_domains and not experiment.exclude_domains, name
            tasks = discover(experiment.tracks, experiment.include_domains,
                             experiment.exclude_domains, experiment.max_instances_per_domain)
            assert len(tasks) == everything, name

    def test_catalog_matches_the_paper_task_generator(self):
        """paper_experiments/generate-benchmark-slurm-tasks.py enumerates every non-Test
        PDDLEnv* in the gym registry and hard-codes puzznic/nasim/pandemic. The harness
        must sweep the same instances or its coverage numbers mean something else."""
        catalog = load_catalog()
        assert catalog["planiverse"] == {"puzznic": 50, "nasim": 18, "pandemic": 7}
        # The generator's filter is `'PDDL' in name and not 'Test' in name` — which
        # takes in the PDDLSearchAndRescueLevel* envs alongside the PDDLEnv* ones, so
        # the catalog must too.
        assert all("PDDL" in d and "Test" not in d for d in catalog["pddlgym"])
        assert len(catalog["pddlgym"]) > 50, "the pddlgym track is the whole registry"
        assert any(d.startswith("PDDLSearchAndRescue") for d in catalog["pddlgym"])

    def test_max_instances_caps_without_exceeding_a_domain(self):
        catalog = load_catalog()
        capped = discover(["pddlgym"], max_instances_per_domain=3)
        by_domain = defaultdict(list)
        for task in capped:
            by_domain[task.domain].append(task)
        for domain, tasks in by_domain.items():
            assert len(tasks) == min(3, catalog["pddlgym"][domain]), domain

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


def write_experiment(exp_dir, k_values, matrix="default"):
    """A shipped matrix with the k sweep narrowed. The tests care about the k *axis*
    being threaded through paths, manifests and aggregation, not about the four
    production values, so they use two and stay fast."""
    write_default_experiment(exp_dir, matrix=matrix)
    details_path = Path(exp_dir) / "exp-details.json"
    details = json.loads(details_path.read_text())
    details["cfgs"]["k-values"] = list(k_values)
    details_path.write_text(json.dumps(details, indent=2) + "\n")
    return Experiment.load(exp_dir)


@pytest.fixture
def sweep(tmp_path):
    experiment = write_experiment(tmp_path / "exp", [5, 10])
    sandbox = Sandbox(tmp_path / "sandbox")
    tasks = discover(["builtin"], include_domains=["delivery", "revisit"])
    runs = generate(experiment, tasks, sandbox)
    return experiment, sandbox, tasks, runs


class TestGenerator:
    def test_generates_one_command_per_run(self, sweep):
        experiment, sandbox, tasks, runs = sweep
        assert len(runs) == len(experiment.planners) * len(tasks) * len(experiment.k_values)
        manifest = json.loads(sandbox.tasks_json.read_text())
        assert manifest["summary"]["runs"] == len(runs)
        assert manifest["summary"]["k-values"] == experiment.k_values
        for planner in experiment.planners:
            for k in experiment.k_values:
                lines = (sandbox.cmds_dir / f"{planner.tag}-k{k}.txt").read_text().strip().splitlines()
                assert len(lines) == len(tasks)
                assert all("ltlbench solve" in line and f"--k {k} " in line for line in lines)
        assert (sandbox.root / "run_local.sh").exists()
        # One array per (planner, k), so the expensive k is separately cancellable.
        assert len(list(sandbox.slurm_dir.glob("*.sbatch"))) == \
               len(experiment.planners) * len(experiment.k_values)

    def test_results_are_kept_apart_per_k(self, sweep):
        """Same planner, same task, different k: different result files. Sharing one
        would make the last k to finish overwrite the rest."""
        experiment, sandbox, tasks, runs = sweep
        paths = {sandbox.result_path("fbi-ltl", "builtin:delivery:0", k) for k in experiment.k_values}
        assert len(paths) == len(experiment.k_values)

    def test_planner_may_narrow_the_k_sweep(self, tmp_path):
        experiment = write_experiment(tmp_path / "exp", [5, 10, 100])
        pinned = tmp_path / "exp" / "planners" / "fbi-ltl.json"
        config = json.loads(pinned.read_text()) | {"k-values": [5]}
        pinned.write_text(json.dumps(config))
        experiment = Experiment.load(tmp_path / "exp")
        by_tag = {p.tag: p for p in experiment.planners}
        assert by_tag["fbi-ltl"].runs_k(experiment.k_values) == [5]
        assert by_tag["fbi-ltl-bfws"].runs_k(experiment.k_values) == [5, 10, 100]

        # And the generated sweep is short by exactly that planner's missing k values,
        # which is what the CLI's NOTE line reports.
        sandbox = Sandbox(tmp_path / "sandbox")
        tasks = discover(["builtin"], include_domains=["delivery"])
        runs = generate(experiment, tasks, sandbox)
        assert len(runs) == (len(experiment.planners) - 1) * len(tasks) * 3 + len(tasks)

    def test_legacy_scalar_k_is_rejected(self, tmp_path):
        """A scalar 'k' predates the sweep, and setup_benchmark.sh reuses an existing
        experiment's planner files — so treating it as a one-element narrowing meant a
        work directory from the older script ran a quarter of the sweep while every
        summary line still said 5/10/100/1000. It has to fail loudly instead."""
        write_experiment(tmp_path / "exp", [5, 10, 100])
        legacy = tmp_path / "exp" / "planners" / "fbi-ltl.json"
        legacy.write_text(json.dumps(json.loads(legacy.read_text()) | {"k": 10}))
        with pytest.raises(ValueError, match="no longer a planner field"):
            Experiment.load(tmp_path / "exp")

    def test_setup_script_strips_a_stale_scalar_k(self, tmp_path):
        """The end-to-end shape of the bug: a work directory created before k was swept
        keeps its planner files (setup_benchmark.sh reuses, never overwrites them), so
        the script has to clear the stale field or the sweep it reports is four times
        the sweep it generates."""
        import subprocess

        exp = tmp_path / "experiment"
        (exp / "planners").mkdir(parents=True)
        template = BENCHMARKS_DIR / "exp-configurations" / "all-configurations"
        (exp / "exp-details.json").write_text((template / "exp-details.json").read_text())
        for source in (template / "planners").glob("*.json"):
            config = json.loads(source.read_text()) | {"k": 5}   # as the old script left it
            (exp / "planners" / source.name).write_text(json.dumps(config, indent=2))

        with pytest.raises(ValueError, match="no longer a planner field"):
            Experiment.load(exp)

        # --apptainer-image + --skip-install so the script generates through
        # `python3 -m ltlbench.cli` (stdlib only) instead of demanding an installed venv.
        image = tmp_path / "prebuilt.sif"
        image.write_bytes(b"")
        result = subprocess.run(
            ["bash", str(BENCHMARKS_DIR / "setup_benchmark.sh"), "--yes",
             "--work-dir", str(tmp_path / "work"), "--exp-dir", str(exp),
             "--apptainer-image", str(image), "--skip-install", "--k-values", "5 10",
             "--tracks", "builtin"],   # builtin alone keeps the assertion below small
            capture_output=True, text=True)
        assert result.returncode == 0, result.stdout + result.stderr
        assert "dropped" in result.stdout

        experiment = Experiment.load(exp)
        assert experiment.k_values == [5, 10]
        for planner in experiment.planners:
            assert planner.runs_k(experiment.k_values) == [5, 10], planner.tag
        runs = json.loads((tmp_path / "work" / "tasks.json").read_text())["runs"]
        assert len(runs) == len(experiment.planners) * len(discover(["builtin"])) * 2

    def test_planner_restricted_to_an_unswept_k_is_rejected(self, tmp_path):
        """It would generate no commands and vanish from the comparison silently."""
        write_experiment(tmp_path / "exp", [5, 10])
        orphan = tmp_path / "exp" / "planners" / "fbi-ltl.json"
        orphan.write_text(json.dumps(json.loads(orphan.read_text()) | {"k-values": [7]}))
        with pytest.raises(ValueError, match="would run nothing"):
            Experiment.load(tmp_path / "exp")

    def test_venv_commands_source_the_activate(self, tmp_path):
        experiment = write_experiment(tmp_path / "exp", [5])
        sandbox = Sandbox(tmp_path / "sandbox")
        generate(experiment, discover(["builtin"], include_domains=["delivery"]), sandbox,
                 venv=tmp_path / "venv")
        line = (sandbox.cmds_dir / "fbi-ltl-k5.txt").read_text().strip()
        assert line.startswith(f". {tmp_path / 'venv' / 'bin' / 'activate'} && ltlbench solve")
        assert json.loads(sandbox.tasks_json.read_text())["launcher"]["kind"] == "venv"

    def test_apptainer_commands_bind_the_sandbox_and_experiment(self, tmp_path):
        """Inside the container the run still writes to the host sandbox and reads the
        host planner config, so both have to be bound at their host paths — otherwise
        the analyzer looks for results in a directory the run never wrote to."""
        experiment = write_experiment(tmp_path / "exp", [5])
        sandbox = Sandbox(tmp_path / "sandbox")
        image = tmp_path / "ltlbench.sif"
        image.write_bytes(b"")
        generate(experiment, discover(["builtin"], include_domains=["delivery"]), sandbox,
                 venv=tmp_path / "venv",  # the image wins: the venv is not in the container
                 apptainer_image=image, apptainer_binds=[tmp_path / "shared"])
        line = (sandbox.cmds_dir / "fbi-ltl-k5.txt").read_text().strip()
        assert line.startswith("apptainer exec --cleanenv ")
        assert "activate" not in line
        assert f"--bind {sandbox.root.resolve()}" in line
        assert f"--bind {(tmp_path / 'exp').resolve()}" in line
        assert f"--bind {(tmp_path / 'shared').resolve()}" in line
        assert f"{image.resolve()} ltlbench solve" in line
        # Everything downstream of the prefix is identical to a venv sweep, so the same
        # sbatch arrays and the same analyzer work either way.
        assert line.endswith(f"--time-limit {experiment.time_limit} --memory-limit {experiment.memory_limit}")
        launcher = json.loads(sandbox.tasks_json.read_text())["launcher"]
        assert launcher == {"kind": "apptainer", "apptainer-image": str(image.resolve()),
                            "venv": str((tmp_path / "venv").resolve())}

    def test_missing_and_killed_are_synthesized(self, sweep):
        experiment, sandbox, tasks, runs = sweep
        first = runs[0]
        sandbox.running_marker(first["planner"], first["task"]["task-id"], first["k"]).write_text("1234")
        rows = load_rows(sandbox)
        statuses = {(r["planner"], r["task_id"], r["k"]): r["status"] for r in rows}
        assert statuses[(first["planner"], first["task"]["task-id"], first["k"])] == "KILLED"
        assert set(statuses.values()) <= {"KILLED", "MISSING"}
        assert not any(is_solved(r) for r in rows)


class TestSolveAnalyzeReport:
    def solve_pair(self, experiment, sandbox, planner_tag, task_id, k):
        planner = next(p for p in experiment.planners if p.tag == planner_tag)
        args = argparse.Namespace(
            planner_cfg=planner.path,
            task_id=task_id,
            k=k,
            results_dir=str(sandbox.results_dir(planner.tag, k)),
            errors_dir=str(sandbox.errors_dir),
            time_limit=60,
            memory_limit=2048,
            skip_existing=False,
        )
        assert solve(args) == 0
        return json.loads(sandbox.result_path(planner.tag, task_id, k).read_text())

    def test_end_to_end_on_builtin_runs(self, sweep, capsys):
        experiment, sandbox, tasks, runs = sweep

        solved = self.solve_pair(experiment, sandbox, "fbi-ltl", "builtin:delivery:0", 5)
        assert solved["status"] == "SOLVED"
        assert solved["metrics"]["k-requested"] == 5
        assert solved["metrics"]["behaviour-count"] == 2
        assert solved["metrics"]["simulator-calls"] > 0

        # The k on the command line wins over anything in the configuration file: the
        # sweep, not the config, decides how many plans this run asks for.
        at_ten = self.solve_pair(experiment, sandbox, "fbi-ltl", "builtin:delivery:0", 10)
        assert at_ten["metrics"]["k-requested"] == 10
        assert at_ten["planner"]["k"] == 10

        # The published planner cannot solve revisit; BFWS can — the harness records
        # the separation the flags were built to measure.
        unsolved = self.solve_pair(experiment, sandbox, "fbi-ltl", "builtin:revisit:0", 5)
        assert unsolved["status"] == "UNSOLVABLE"
        recovered = self.solve_pair(experiment, sandbox, "fbi-ltl-bfws", "builtin:revisit:0", 5)
        assert recovered["status"] == "SOLVED"

        analysis_dir = analyze(sandbox.root, per_domain=True)
        summary = json.loads((analysis_dir / "summary.json").read_text())
        assert summary["k-values"] == [5, 10]
        assert summary["planners"]["fbi-ltl"]["overall"]["mean-solve-seconds"] is not None
        # Two solved runs pooled (delivery at k=5 and k=10), but one at each k.
        assert summary["planners"]["fbi-ltl"]["overall"]["solved"] == 2
        assert summary["planners"]["fbi-ltl"]["by-k"]["5"]["solved"] == 1
        assert summary["planners"]["fbi-ltl"]["by-k"]["10"]["solved"] == 1
        assert summary["planners"]["fbi-ltl"]["by-k"]["5"]["statuses"]["UNSOLVABLE"] == 1
        assert summary["planners"]["fbi-ltl"]["by-k"]["10"]["statuses"]["UNSOLVABLE"] == 0
        assert summary["planners"]["fbi-ltl-bfws"]["by-k"]["5"]["solved"] == 1
        # Runs the sweep listed but nobody ran are counted, never silently dropped:
        # two tasks at each of two k values.
        assert summary["planners"]["fbi-ltl-naive"]["overall"]["statuses"]["MISSING"] == 4
        # Head-to-head is per k, because behaviour counts are only comparable within one.
        assert set(summary["head-to-head"]) == {"5", "10"}

        report_dir = report(sandbox.root)
        payload = json.loads((report_dir / "report.json").read_text())
        assert payload["diversity-scores"]["fbi-ltl-bfws"]["builtin"] > 0
        assert payload["diversity-scores-by-k"]["fbi-ltl-bfws"]["5"]["builtin"] > 0
        assert (report_dir / "coverage.tex").read_text().startswith("% ")

    def test_skip_existing(self, sweep, capsys):
        experiment, sandbox, tasks, runs = sweep
        self.solve_pair(experiment, sandbox, "fbi-ltl", "builtin:delivery:0", 5)
        planner = next(p for p in experiment.planners if p.tag == "fbi-ltl")
        args = argparse.Namespace(
            planner_cfg=planner.path,
            task_id="builtin:delivery:0",
            k=5,
            results_dir=str(sandbox.results_dir("fbi-ltl", 5)),
            errors_dir=str(sandbox.errors_dir),
            time_limit=60,
            memory_limit=2048,
            skip_existing=True,
        )
        assert solve(args) == 0
        assert "skip (exists)" in capsys.readouterr().out


SMOKE_K_VALUES = [5, 1000]


@pytest.fixture(scope="module")
def swept(tmp_path_factory):
    """Every shipped configuration run over two builtin tasks at the smallest and the
    largest k, once for the whole module. k=1000 is in here on purpose: it is the corner
    where every planner runs out of behaviours and falls through to the top-k fill, and
    it is the one that would break first."""
    tmp_path = tmp_path_factory.mktemp("all-configurations")
    experiment = Experiment.load(BENCHMARKS_DIR / "exp-configurations" / "all-configurations")
    sandbox = Sandbox(tmp_path / "sandbox")
    tasks = discover(["builtin"], include_domains=["three-route", "wide-delivery"])
    generate(experiment, tasks, sandbox)
    payloads = {}
    for planner in experiment.planners:
        for task in tasks:
            for k in SMOKE_K_VALUES:
                args = argparse.Namespace(
                    planner_cfg=planner.path, task_id=task.task_id, k=k,
                    results_dir=str(sandbox.results_dir(planner.tag, k)),
                    errors_dir=str(sandbox.errors_dir),
                    time_limit=120, memory_limit=4096, skip_existing=False,
                )
                assert solve(args) == 0
                payloads[(planner.tag, task.task_id, k)] = json.loads(
                    sandbox.result_path(planner.tag, task.task_id, k).read_text()
                )
    return experiment, sandbox, payloads


class TestAllConfigurationsRun:
    """The full matrix, actually run. A configuration that parses but crashes in search
    is worse than a missing one: the sweep records ERROR for every task it touches, and
    the failure only shows up after the cluster time is spent."""

    def test_every_configuration_solves_at_every_k(self, swept):
        experiment, _, payloads = swept
        for (tag, task_id, k), payload in payloads.items():
            assert payload["status"] == "SOLVED", (
                f"{tag} on {task_id} at k={k}: {payload['status']} — {payload['logs']}"
            )
            assert payload["metrics"]["plans-found"] > 0
            assert payload["metrics"]["k-requested"] == k

    def test_the_shipped_experiments_sweep_the_paper_k_values(self):
        """5, 10, 100, 1000 — the sweep every experiment in the paper is run over."""
        for name in ("all-configurations", "default", "ablation"):
            experiment = Experiment.load(BENCHMARKS_DIR / "exp-configurations" / name)
            assert experiment.k_values == [5, 10, 100, 1000], name
            for planner in experiment.planners:
                assert planner.runs_k(experiment.k_values) == [5, 10, 100, 1000], (
                    f"{name}/{planner.tag} narrows the sweep; the shipped matrices "
                    f"should run every configuration at every k"
                )

    def test_raising_k_never_loses_plans(self, swept):
        """More requested plans cannot mean fewer returned: the forbid loop and the
        top-k fill both run to exhaustion, so k only ever raises the ceiling."""
        _, _, payloads = swept
        low, high = min(SMOKE_K_VALUES), max(SMOKE_K_VALUES)
        for (tag, task_id, k) in [key for key in payloads if key[2] == low]:
            assert payloads[(tag, task_id, high)]["metrics"]["plans-found"] >= \
                   payloads[(tag, task_id, low)]["metrics"]["plans-found"], (
                f"{tag} on {task_id} returned fewer plans at k={high} than at k={low}"
            )

    @pytest.mark.parametrize("ltl, dfa", [("iw-old-ltl", "iw-old-dfa"), ("iw-new-ltl", "iw-new-dfa")])
    def test_the_dfa_monitor_changes_cost_not_decisions(self, swept, ltl, dfa):
        """monitor='progression' compiles each behaviour once and carries a residual per
        node; by the progression theorem its per-step verdict equals evaluating the whole
        prefix, so the pair must agree on every column except the clock — at every k. If
        this fails the benchmark's monitor comparison is measuring a behaviour change,
        not a cost one."""
        _, _, payloads = swept
        for (tag, task_id, k) in [key for key in payloads if key[0] == ltl]:
            trace, progression = payloads[(ltl, task_id, k)], payloads[(dfa, task_id, k)]
            for column in ("plans-found", "behaviour-count", "simulator-calls",
                           "nodes-generated", "searches", "plan-lengths"):
                assert trace["metrics"][column] == progression["metrics"][column], (
                    f"{column} differs on {task_id} at k={k} between {ltl} and {dfa}"
                )

    @pytest.mark.parametrize("k", SMOKE_K_VALUES)
    def test_bfws_reaches_more_behaviours_than_the_naive_baseline(self, swept, k):
        """The separation the suite exists to measure: same search, dimensions or not."""
        _, _, payloads = swept
        task = "builtin:three-route:0"
        assert payloads[("bfws-plain", task, k)]["metrics"]["behaviour-count"] >= \
               payloads[("naive-bfws", task, k)]["metrics"]["behaviour-count"]
        assert payloads[("iw-old-ltl", task, k)]["metrics"]["behaviour-count"] >= \
               payloads[("naive-iw", task, k)]["metrics"]["behaviour-count"]


def test_slug_is_filesystem_safe():
    assert slug_of("builtin:fork-join:0") == "builtin_fork-join_0"


class TestSetupScriptPrompts:
    """setup_benchmark.sh's prompt helpers, exercised as themselves.

    `ask_yes_no` hands `ask` a variable to write into, and bash scoping is dynamic: a
    `local` in `ask` named the same as that variable silently shadows it, so the answer
    is written to the shadow and lost on return. That failure mode is invisible — the
    prompt appears, accepts input, and returns its default — and it disabled the
    Apptainer option entirely. These pin the round-trip rather than the implementation.
    """

    SETUP_SCRIPT = BENCHMARKS_DIR / "setup_benchmark.sh"

    def helpers(self):
        """The ask/ask_yes_no definitions lifted out of the script, so the test runs the
        shipped code rather than a copy of it."""
        import re

        text = self.SETUP_SCRIPT.read_text()
        out = []
        for name in ("ask", "ask_yes_no"):
            match = re.search(rf"^{name}\(\) \{{\n(?:.*\n)*?^\}}$", text, re.MULTILINE)
            assert match, f"could not find {name}() in {self.SETUP_SCRIPT}"
            out.append(match.group(0))
        return "\n".join(out)

    def run(self, snippet):
        """Non-interactive: ASSUME_YES or a non-tty stdin makes ask() take the default."""
        import subprocess

        script = f'ASSUME_YES="no"\n{self.helpers()}\n{snippet}'
        result = subprocess.run(["bash", "-c", script], capture_output=True, text=True)
        assert result.returncode == 0, result.stderr
        return result.stdout.strip().splitlines()[-1]

    def run_typed(self, snippet, typed, tmp_path):
        """Interactive: a real pty, because `ask` reads stdin only when it is a terminal
        — piping answers in would silently exercise the default branch instead, which is
        the branch that was never broken."""
        import os, pty, select

        target = tmp_path / "reply"
        script = (f'ASSUME_YES="no"\n{self.helpers()}\n{snippet}\n'
                  f'printf "%s" "$REPLY_VAR" > {target}')
        pid, fd = pty.fork()
        if pid == 0:
            os.execvp("bash", ["bash", "-c", script])
            os._exit(1)
        os.write(fd, f"{typed}\n".encode())
        while True:
            ready, _, _ = select.select([fd], [], [], 10)
            if not ready:
                break
            try:
                if not os.read(fd, 1024):
                    break
            except OSError:
                break
        _, status = os.waitpid(pid, 0)
        assert os.waitstatus_to_exitcode(status) == 0
        return target.read_text()

    @pytest.mark.parametrize("default, expected", [("yes", "yes"), ("no", "no")])
    def test_ask_yes_no_returns_the_default_when_not_prompting(self, default, expected):
        assert self.run(
            f'ASSUME_YES=yes; ask_yes_no "Build?" "{default}" REPLY_VAR; echo "$REPLY_VAR"'
        ) == expected

    @pytest.mark.parametrize("typed, expected",
                             [("yes", "yes"), ("y", "yes"), ("YES", "yes"), ("1", "yes"),
                              ("no", "no"), ("n", "no"), ("nonsense", "no"), ("", "no")])
    def test_ask_yes_no_honours_what_was_typed(self, typed, expected, tmp_path):
        """The default is 'no', so a bug that drops the answer looks like a pass for
        every 'no' case and a failure only for the 'yes' ones — which is exactly how it
        went unnoticed."""
        assert self.run_typed('ask_yes_no "Build?" "no" REPLY_VAR', typed, tmp_path) == expected

    def test_ask_returns_what_was_typed(self, tmp_path):
        assert self.run_typed('ask "Where" "fallback" REPLY_VAR', "/tmp/chosen",
                              tmp_path) == "/tmp/chosen"

    def test_ask_writes_to_the_name_it_is_given(self):
        assert self.run('ask "Where" "fallback" TARGET; echo "$TARGET"') == "fallback"

    def test_ask_refuses_a_name_it_would_shadow(self):
        """The guard that turns the silent bug into a loud one."""
        import subprocess

        script = f'ASSUME_YES=yes\n{self.helpers()}\nask "x" "y" __value; echo "$__value"'
        result = subprocess.run(["bash", "-c", script], capture_output=True, text=True)
        assert result.returncode == 70
        assert "shadow" in result.stderr
