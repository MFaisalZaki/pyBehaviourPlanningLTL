"""ltlbench CLI: init / tasks / generate / solve / analyze / report.

Dispatch is lazy on purpose — only `solve` imports the planning stack, so every other
stage runs on a machine without behaviour_planning_ltl installed.
"""

import argparse
import json
import sys
from pathlib import Path


def _add_init(subparsers):
    p = subparsers.add_parser("init", help="write an experiment configuration")
    p.add_argument("--exp-dir", required=True)
    p.add_argument("--matrix", choices=("default", "all"), default="default",
                   help="'all' writes the full planner matrix: old/new IW x LTL/DFA "
                        "behaviours, BFWS without/with h_B, and the naive counterpart "
                        "of each search (default: the four-row set)")
    p.add_argument("--force", action="store_true")
    p.set_defaults(func=_init)


def _init(args):
    from .config import write_default_experiment

    path = write_default_experiment(args.exp_dir, force=args.force, matrix=args.matrix)
    planners = sorted(p.stem for p in (Path(args.exp_dir) / "planners").glob("*.json"))
    print(f"wrote {path} (+ planners/: {' '.join(planners)})")
    return 0


def _add_catalog(subparsers):
    p = subparsers.add_parser(
        "catalog",
        help="show the instance catalog, or rediscover it from the installed environments")
    p.add_argument("--refresh", action="store_true",
                   help="import pddlgym and rewrite catalog.json with the real per-domain "
                        "problem counts (the only ltlbench stage other than solve that "
                        "needs the environments installed)")
    p.set_defaults(func=_catalog)


def _catalog(args):
    from .tasks import CATALOG_PATH, load_catalog, refresh_catalog

    if args.refresh:
        path, changes = refresh_catalog()
        print(f"refreshed {path}")
        print(json.dumps(changes, indent=2))
    tracks = load_catalog()
    for track, domains in tracks.items():
        empty = sum(1 for count in domains.values() if count == 0)
        note = f" ({empty} with no problem files)" if empty else ""
        print(f"{track:12} domains={len(domains):4} instances={sum(domains.values()):5}{note}")
    print(f"catalog: {CATALOG_PATH}")
    return 0


def _add_tasks(subparsers):
    p = subparsers.add_parser("tasks", help="list the task catalog for an experiment")
    p.add_argument("--exp-dir", required=True)
    p.set_defaults(func=_tasks)


def _tasks(args):
    from .config import Experiment
    from .tasks import discover, summarize

    experiment = Experiment.load(args.exp_dir)
    tasks = discover(experiment.tracks, experiment.include_domains, experiment.exclude_domains,
                     experiment.max_instances_per_domain)
    print(json.dumps(summarize(tasks), indent=2))
    for task in tasks:
        print(task.task_id)
    return 0


def _add_generate(subparsers):
    p = subparsers.add_parser("generate", help="write the sandbox: commands, slurm arrays, run_local.sh")
    p.add_argument("--exp-dir", required=True)
    p.add_argument("--sandbox", required=True)
    p.add_argument("--venv", default=None, help="venv whose activate each command sources")
    p.add_argument("--apptainer-image", default=None,
                   help="run each command inside this .sif instead of sourcing a venv")
    p.add_argument("--apptainer-bind", action="append", default=[], metavar="PATH[:DEST]",
                   help="extra bind mount (repeatable); the sandbox and experiment dirs "
                        "are always bound")
    p.add_argument("--skip-existing", action="store_true", help="commands skip runs with results")
    p.set_defaults(func=_generate)


def _generate(args):
    from .config import Experiment
    from .generator import Sandbox, generate
    from .tasks import discover

    experiment = Experiment.load(args.exp_dir)
    tasks = discover(experiment.tracks, experiment.include_domains, experiment.exclude_domains,
                     experiment.max_instances_per_domain)
    sandbox = Sandbox(args.sandbox)
    runs = generate(
        experiment, tasks, sandbox,
        venv=args.venv,
        skip_existing=args.skip_existing,
        apptainer_image=args.apptainer_image,
        apptainer_binds=args.apptainer_bind,
    )
    print(f"{len(runs)} (planner, task, k) runs -> {sandbox.root}")
    print(f"planners: {' '.join(p.tag for p in experiment.planners)}")
    print(f"k values: {' '.join(str(k) for k in experiment.k_values)}")
    # A planner may narrow the sweep, and a narrowed sweep that reports the experiment's
    # k values reads as complete when it is not. Name the exceptions.
    narrowed = [(p.tag, p.runs_k(experiment.k_values)) for p in experiment.planners
                if p.runs_k(experiment.k_values) != experiment.k_values]
    for tag, values in narrowed:
        print(f"  NOTE: {tag} runs only k={','.join(str(k) for k in values)} "
              f"(its own \"k-values\"), not the full sweep")
    expected = len(experiment.planners) * len(tasks) * len(experiment.k_values)
    if len(runs) != expected:
        print(f"  {expected - len(runs)} of {expected} (planner, task, k) combinations are "
              f"not generated — see the notes above and any per-planner \"tracks\"")
    if args.apptainer_image:
        print(f"runs in: {args.apptainer_image}")
    print(f"submit:  {sandbox.slurm_dir / 'submit_all.sh'}")
    print(f"local:   {sandbox.root / 'run_local.sh'} [jobs]")
    return 0


def _add_solve(subparsers):
    p = subparsers.add_parser("solve", help="run one (planner, task) pair under limits")
    p.add_argument("--planner-cfg", required=True)
    p.add_argument("--task-id", required=True, help="track:domain:instance")
    p.add_argument("--k", type=int, default=None,
                   help="plans requested; overrides the planner config (the sweep sets it)")
    p.add_argument("--results-dir", required=True)
    p.add_argument("--errors-dir", required=True)
    p.add_argument("--time-limit", type=int, required=True, help="seconds")
    p.add_argument("--memory-limit", type=int, required=True, help="MiB")
    p.add_argument("--skip-existing", action="store_true")
    p.set_defaults(func=_solve)


def _solve(args):
    from .runner import solve

    return solve(args)


def _add_analyze(subparsers):
    p = subparsers.add_parser("analyze", help="collect results into analysis/")
    p.add_argument("--sandbox", required=True)
    p.add_argument("--per-domain", action="store_true")
    p.set_defaults(func=_analyze)


def _analyze(args):
    from .analyzer import analyze

    out = analyze(args.sandbox, per_domain=args.per_domain)
    print(f"analysis -> {out}")
    print((Path(out) / "summary.txt").read_text())
    return 0


def _add_report(subparsers):
    p = subparsers.add_parser("report", help="write report/: text + LaTeX tables + report.json")
    p.add_argument("--sandbox", required=True)
    p.set_defaults(func=_report)


def _report(args):
    from .report import report

    out = report(args.sandbox)
    print(f"report -> {out}")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(prog="ltlbench", description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    for add in (_add_init, _add_catalog, _add_tasks, _add_generate, _add_solve,
                _add_analyze, _add_report):
        add(subparsers)
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
