"""Command line entry point: ``ltlbench <command>``."""

from __future__ import annotations

import argparse
import json
import sys
from typing import List, Optional

from . import __version__
from .tasks import SUITES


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
        description='Benchmark harness for pyBehaviourPlanningLTL (FBI_LTL).',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            'typical flow:\n'
            '  ltlbench init      --exp-dir exp-1\n'
            '  ltlbench discover  --suites toy pddlgym\n'
            '  ltlbench generate  --exp-dir exp-1 --sandbox-dir sandbox --venv-dir venv\n'
            '  bash sandbox/slurm/submit_all.sh          # or: bash sandbox/run_local.sh 8\n'
            '  ltlbench analyze   --sandbox-dir sandbox --per-domain\n'
        ),
    )
    parser.add_argument('--version', action='version', version=f'ltlbench {__version__}')
    subparsers = parser.add_subparsers(dest='command')

    init = subparsers.add_parser('init', help='write a starter experiment directory')
    init.add_argument('--exp-dir', required=True)
    init.add_argument('--time-limit', help='e.g. 00:30:00 or 30m')
    init.add_argument('--memory-limit', help='e.g. 8GB')
    init.set_defaults(func=_init)

    discover = subparsers.add_parser('discover', help='list the tasks of the selected suites')
    discover.add_argument('--suites', nargs='+', choices=list(SUITES), default=None)
    discover.add_argument('--tasks-file', help='custom task list (JSON), replaces the built-ins')
    discover.add_argument('--json', dest='as_json', action='store_true')
    discover.set_defaults(func=_discover)

    generate = subparsers.add_parser(
        'generate', help='generate one run command per (planner, task) plus slurm arrays')
    generate.add_argument('--exp-dir', required=True)
    generate.add_argument('--sandbox-dir', required=True)
    generate.add_argument('--suites', nargs='+', choices=list(SUITES), default=None,
                          help='override the experiment\'s suite selection')
    generate.add_argument('--tasks-file', help='custom task list (JSON), replaces the built-ins')
    generate.add_argument('--venv-dir', help='virtualenv whose python runs the commands')
    generate.add_argument('--skip-existing', action='store_true',
                          help='skip pairs that already have a result (resume a sweep)')
    generate.add_argument('--local-jobs', type=int, default=4,
                          help='default parallelism baked into run_local.sh (default: 4)')
    generate.set_defaults(func=_generate)

    solve = subparsers.add_parser('solve', help='run ONE (planner, task) pair (called by slurm)')
    solve.add_argument('--planner-cfg', required=True)
    solve.add_argument('--task-id', required=True)
    solve.add_argument('--suite', required=True)
    solve.add_argument('--domain', required=True)
    solve.add_argument('--instance', required=True)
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
    analyze.add_argument('--per-domain', action='store_true', help='add a per-domain table')
    analyze.set_defaults(func=_analyze)

    return parser


# ----------------------------------------------------------------------
# Dispatch (imports stay inside, so `solve` is the only path that needs
# behaviour_planning_ltl)
# ----------------------------------------------------------------------

def _init(args) -> int:
    from .config import write_default_experiment
    path = write_default_experiment(args.exp_dir, args.time_limit, args.memory_limit)
    print(f'Wrote {path} and starter planner configurations in {args.exp_dir}/planners')
    return 0


def _discover(args) -> int:
    from .tasks import collect_tasks, summarize
    tasks = collect_tasks({'suites': args.suites} if args.suites else {},
                          tasks_file=args.tasks_file, suites=args.suites)
    if args.as_json:
        json.dump([t.to_dict() for t in tasks], sys.stdout, indent=2)
        print()
        return 0
    print(summarize(tasks))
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


if __name__ == '__main__':
    sys.exit(main())
