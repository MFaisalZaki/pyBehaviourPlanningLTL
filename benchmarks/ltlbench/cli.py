"""Command line entry point: ``ltlbench <command>`` (or ``python -m ltlbench.cli``)."""

from __future__ import annotations

import argparse
import json
import sys
from typing import List, Optional

from . import __version__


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
        description='Benchmark harness for pyBehaviourPlanningLTL (FBI over simulators).',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            'typical flow:\n'
            '  ltlbench init      --exp-dir exp-1\n'
            '  ltlbench discover  --pddlgym\n'
            '  ltlbench generate  --exp-dir exp-1 --sandbox-dir sandbox --pddlgym --venv-dir venv\n'
            '  bash sandbox/slurm/submit_all.sh      # or: bash sandbox/run_local.sh 8\n'
            '  ltlbench analyze   --sandbox-dir sandbox\n'
        ),
    )
    parser.add_argument('--version', action='version', version=f'ltlbench {__version__}')
    subparsers = parser.add_subparsers(dest='command')

    init = subparsers.add_parser('init', help='write a starter experiment directory')
    init.add_argument('--exp-dir', required=True)
    init.add_argument('--time-limit', help='e.g. 00:30:00 or 30m')
    init.add_argument('--memory-limit', help='e.g. 8GB')
    init.set_defaults(func=_init)

    discover = subparsers.add_parser('discover', help='list the tasks a sweep would run')
    _add_task_arguments(discover)
    discover.add_argument('--json', dest='as_json', action='store_true',
                          help='dump the task list as JSON instead of a summary')
    discover.set_defaults(func=_discover)

    generate = subparsers.add_parser(
        'generate', help='one solve command per (planner, task), plus slurm arrays')
    generate.add_argument('--exp-dir', required=True,
                          help='experiment directory (exp-details.json + planners/)')
    generate.add_argument('--sandbox-dir', required=True,
                          help='where commands, results and logs are written')
    _add_task_arguments(generate)
    generate.add_argument('--venv-dir', help='virtualenv the commands should activate')
    generate.add_argument('--skip-existing', action='store_true',
                          help='skip pairs that already have a result (resume a sweep)')
    generate.add_argument('--local-jobs', type=int, default=4,
                          help='default parallelism baked into run_local.sh (default: 4)')
    generate.set_defaults(func=_generate)

    solve = subparsers.add_parser('solve', help='run ONE (planner, task) pair (called by slurm)')
    solve.add_argument('--planner-cfg', required=True)
    solve.add_argument('--suite', required=True)
    solve.add_argument('--env', required=True)
    solve.add_argument('--index', type=int, required=True)
    solve.add_argument('--task-id', required=True)
    solve.add_argument('--results-dir', required=True)
    solve.add_argument('--errors-dir', default=None)
    solve.add_argument('--time-limit', type=int, default=1800,
                       help='seconds; 0 disables the runner-side limit')
    solve.add_argument('--memory-limit', type=int, default=8192,
                       help='MB; 0 disables the runner-side limit')
    solve.set_defaults(func=_solve)

    analyze = subparsers.add_parser('analyze', help='aggregate results into a CSV and a report')
    analyze.add_argument('--sandbox-dir', required=True)
    analyze.add_argument('--results-dir', default=None, help='default: <sandbox>/results')
    analyze.add_argument('--output-dir', default=None, help='default: <sandbox>/analysis')
    analyze.add_argument('--per-env', action='store_true', help='add a per-environment table')
    analyze.set_defaults(func=_analyze)

    return parser


def _add_task_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument('--pddlgym', action='store_true',
                        help='enumerate the installed PDDLGym problem sets')
    parser.add_argument('--envs', nargs='+', default=None,
                        help='PDDLGym environment names (default: the paper set)')
    parser.add_argument('--task-list', action='append', default=None, metavar='FILE',
                        help='explicit task list JSON '
                             '([{"suite": ..., "env": ..., "index": ...}]); repeatable')


# Dispatch — imports stay inside, so `solve` is the only path that needs the planner.

def _init(args) -> int:
    from .config import write_default_experiment
    path = write_default_experiment(args.exp_dir, args.time_limit, args.memory_limit)
    print(f'Wrote {path} and starter planner configurations in {args.exp_dir}/planners')
    return 0


def _discover(args) -> int:
    from .generator import collect_tasks
    from .tasks import summarize

    tasks = collect_tasks(args)
    if args.as_json:
        json.dump([t.to_dict() for t in tasks], sys.stdout, indent=2)
        print()
        return 0
    counts = summarize(tasks)
    print(f'{len(tasks)} tasks')
    for suite, count in sorted(counts['instances_per_suite'].items()):
        print(f'  {suite:<12} {count:>6} instances')
    print()
    print(f'{"suite":<12}{"environment":<36}{"instances":>10}')
    print('-' * 58)
    for env, count in sorted(counts['instances_per_env'].items()):
        suite, name = env.split('/', 1)
        print(f'{suite:<12}{name[:35]:<36}{count:>10}')
    return 0


def _generate(args) -> int:
    from .generator import generate
    return generate(args)


def _solve(args) -> int:
    from .runner import solve_pair
    return solve_pair(args)


def _analyze(args) -> int:
    from .analyzer import analyze
    return analyze(args)


if __name__ == '__main__':
    sys.exit(main())
