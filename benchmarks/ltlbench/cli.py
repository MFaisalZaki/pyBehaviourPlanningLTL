"""Command line entry point: ``ltlbench <command>``."""

from __future__ import annotations

import argparse
import json
import sys
from typing import List, Optional

from . import __version__
from .tasks import TRACKS


def main(argv: Optional[List[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, 'func', None):
        parser.print_help()
        return 1
    return args.func(args) or 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog='ltlbench',
        description='Benchmark harness for pyBehaviourPlanningLTL (diverse planning over simulators).',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            'typical flow:\n'
            '  ltlbench init      --exp-dir exp-1\n'
            '  ltlbench discover  --tracks pddlgym toy\n'
            '  ltlbench generate  --exp-dir exp-1 --sandbox-dir sandbox --venv-dir venv\n'
            '  bash sandbox/slurm/submit_all.sh          # or: bash sandbox/run_local.sh 8\n'
            '  ltlbench analyze   --sandbox-dir sandbox\n'
        ),
    )
    parser.add_argument('--version', action='version', version=f'ltlbench {__version__}')
    subparsers = parser.add_subparsers(dest='command')

    # -- init ----------------------------------------------------------
    init = subparsers.add_parser('init', help='write a starter experiment directory')
    init.add_argument('--exp-dir', required=True)
    init.add_argument('--time-limit', help='e.g. 00:30:00 or 30m')
    init.add_argument('--memory-limit', help='e.g. 8GB')
    init.set_defaults(func=_init)

    # -- discover ------------------------------------------------------
    discover = subparsers.add_parser('discover', help='list the catalogued tasks')
    _add_task_arguments(discover)
    discover.add_argument('--json', dest='as_json', action='store_true',
                          help='dump the task list as JSON instead of a summary')
    discover.set_defaults(func=_discover)

    # -- generate ------------------------------------------------------
    generate = subparsers.add_parser(
        'generate', help='generate one run command per (planner, task) plus slurm arrays')
    generate.add_argument('--exp-dir', required=True,
                          help='experiment directory (exp-details.json + planners/)')
    generate.add_argument('--sandbox-dir', required=True,
                          help='where commands, results and logs are written')
    _add_task_arguments(generate)
    generate.add_argument('--venv-dir', help='virtualenv the commands should activate')
    generate.add_argument('--apptainer-image', help='run each command inside this image instead')
    generate.add_argument('--skip-existing', action='store_true',
                          help='skip pairs that already have a result (resume a sweep)')
    generate.add_argument('--local-jobs', type=int, default=4,
                          help='default parallelism baked into run_local.sh (default: 4)')
    generate.set_defaults(func=_generate)

    # -- solve ---------------------------------------------------------
    solve = subparsers.add_parser('solve', help='run ONE (planner, task) pair (called by slurm)')
    solve.add_argument('--planner-cfg', required=True)
    solve.add_argument('--envname', required=True)
    solve.add_argument('--index', type=int, required=True)
    solve.add_argument('--track', required=True, choices=list(TRACKS))
    solve.add_argument('--task-id', required=True)
    solve.add_argument('--results-dir', required=True)
    solve.add_argument('--errors-dir', default=None)
    solve.add_argument('--time-limit', type=int, default=1800,
                       help='seconds; 0 disables the runner-side limit')
    solve.add_argument('--memory-limit', type=int, default=8192,
                       help='MB; 0 disables the runner-side limit')
    solve.set_defaults(func=_solve)

    # -- analyze -------------------------------------------------------
    analyze = subparsers.add_parser('analyze', help='aggregate results into a CSV and a report')
    analyze.add_argument('--sandbox-dir', required=True)
    analyze.add_argument('--results-dir', default=None, help='default: <sandbox>/results')
    analyze.add_argument('--output-dir', default=None, help='default: <sandbox>/analysis')
    analyze.add_argument('--per-domain', action='store_true', help='add a per-environment table')
    analyze.set_defaults(func=_analyze)

    # -- report --------------------------------------------------------
    report = subparsers.add_parser('report', help='paper-ready tables (text + LaTeX)')
    report.add_argument('--sandbox-dir', required=True)
    report.add_argument('--results-dir', default=None, help='default: <sandbox>/results')
    report.add_argument('--output-dir', default=None, help='default: <sandbox>/report')
    report.set_defaults(func=_report)

    return parser


def _add_task_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument('--tracks', nargs='+', choices=list(TRACKS), default=None,
                        help='restrict to these tracks (default: the experiment setting)')
    parser.add_argument('--envs', nargs='+', default=None,
                        help='glob patterns of environments to include')
    parser.add_argument('--exclude-envs', nargs='+', default=None,
                        help='glob patterns of environments to drop')
    parser.add_argument('--max-instances-per-domain', type=int, default=None,
                        help='cap per environment (0 or negative: no cap)')
    parser.add_argument('--probe', action='store_true',
                        help='import pddlgym and use the real problem counts '
                             'instead of the static catalogue')


# ----------------------------------------------------------------------
# Dispatch (imports stay inside, so `solve` is the only path needing the planner)
# ----------------------------------------------------------------------

def _init(args) -> int:
    from .config import write_default_experiment
    path = write_default_experiment(args.exp_dir, args.time_limit, args.memory_limit)
    print(f'Wrote {path} and starter planner configurations in {args.exp_dir}/planners')
    return 0


def _discover(args) -> int:
    from .generator import collect_tasks
    from .tasks import summarize

    tasks = collect_tasks(None, args)
    if args.as_json:
        json.dump([t.to_dict() for t in tasks], sys.stdout, indent=2)
        print()
        return 0

    counts = summarize(tasks)
    print(f'{len(tasks)} tasks')
    for track, count in sorted(counts['instances_per_track'].items()):
        print(f'  {track:<12} {count:>5} instances, '
              f'{counts["domains_per_track"].get(track, 0)} environments')
    print()
    print(f'{"track":<12}{"environment":<32}{"instances":>10}')
    print('-' * 54)
    grouped = {}
    for task in tasks:
        grouped[(task.track, task.envname)] = grouped.get((task.track, task.envname), 0) + 1
    for (track, envname), count in sorted(grouped.items()):
        print(f'{track:<12}{envname[:31]:<32}{count:>10}')
    return 0


def _generate(args) -> int:
    from .generator import generate
    return generate(args)


def _solve(args) -> int:
    from .runner import solve
    return solve(args)


def _analyze(args) -> int:
    from .analyzer import analyze
    return analyze(args)


def _report(args) -> int:
    from .report import report
    return report(args)


if __name__ == '__main__':
    sys.exit(main())
