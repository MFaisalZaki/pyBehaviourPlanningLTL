"""Run one (planner, task) pair and dump a JSON result.

The only stage that imports the planner stack (and, for real tasks, pddlgym +
planiverse), and the only one that runs on a compute node.

Limits are enforced twice, aspbench-style: the runner arms the planner's own
solver_timeout plus a SIGALRM backstop and an address-space cap, and slurm gets the same
limits plus headroom. A task that runs out of time comes back as a TIMEOUT row — with
the plans it had already found, since ForbiddenBehaviorLTLPlanner keeps plan_set across
the raise — rather than as a missing file and a line in the accounting log.

Statuses:

    SOLVED    at least one plan came back
    NO_PLANS  the search exhausted the space and found nothing — for an unsolvable or
              over-constrained task this is the honest answer, not a failure
    TIMEOUT   the time limit fired; metrics carry whatever was found first
    MEMOUT    the memory limit fired
    ERROR     it crashed; the traceback lands in errors/
    KILLED    marker left behind by a job the scheduler killed (analyze reads it)
"""

from __future__ import annotations

import json
import os
import platform
import re
import resource
import signal
import socket
import time
import traceback
from typing import Any, Callable, Dict, List, Optional

SOLVED = 'SOLVED'
NO_PLANS = 'NO_PLANS'
TIMEOUT = 'TIMEOUT'
MEMOUT = 'MEMOUT'
ERROR = 'ERROR'
KILLED = 'KILLED'

# Objects tracked by the 'resources' dimension per environment — the lists the paper's
# run-benchmark.py hardcodes, kept here so a sweep reproduces them.
DEFAULT_RESOURCE_OBJECTS: Dict[str, List[str]] = {
    'PDDLEnvGripper-v0': ['right:default', 'left:default'],
    'PDDLEnvEasygripper-v0': ['left:gripper', 'right:gripper'],
    'PDDLEnvDepot-v0': ['truck1:truck', 'truck0:truck'],
    'PDDLEnvBaking-v0': ['oven-0:oven', 'oven-1:oven'],
    'PDDLEnvMeetpass-v0': ['train1:default', 'train2:default'],
    'PDDLEnvTravel-v0': [
        'car-3:car', 'car-1:car', 'car-2:car',
        'plane-0:plane', 'plane-1:plane', 'plane-2:plane', 'plane-3:plane',
        'plane-4:plane', 'plane-5:plane', 'plane-6:plane', 'plane-7:plane',
        'plane-8:plane',
    ],
}

BUDGET_FRACTIONS = (0.1, 0.25, 0.5, 0.75, 1.0)


class _LimitReached(Exception):
    def __init__(self, status: str, detail: str):
        super().__init__(detail)
        self.status = status
        self.detail = detail


def _slug(task_id: str) -> str:
    return re.sub(r'[^A-Za-z0-9_.-]+', '_', task_id)


def _install_limits(time_limit: int, memory_limit_mb: int) -> None:
    if time_limit and time_limit > 0:
        def on_alarm(_signum, _frame):
            raise _LimitReached(TIMEOUT, f'SIGALRM after {time_limit}s (runner backstop).')
        signal.signal(signal.SIGALRM, on_alarm)
        # The planner's own solver_timeout is armed slightly tighter, so this alarm only
        # fires when the process is stuck outside the search loop.
        signal.alarm(time_limit + 30)
    if memory_limit_mb and memory_limit_mb > 0:
        limit_bytes = memory_limit_mb * 1024 * 1024
        try:
            resource.setrlimit(resource.RLIMIT_AS, (limit_bytes, limit_bytes))
        except (ValueError, OSError):
            pass  # some hosts forbid lowering it; slurm remains the backstop


def build_environment_and_dimensions(suite: str, env_name: str, index: int,
                                     dimension_names: List[str]):
    """Resolve a task to (env, dimensions). PDDLGym is first-class; Planiverse
    environments route through their own wrappers like the paper harness does."""
    import warnings
    warnings.filterwarnings('ignore')

    if suite == 'pddlgym':
        import pddlgym
        from planiverse.simulator.wrappers.pddlgymenv import PDDLGymEnv
        gym_env = pddlgym.make(env_name)
        gym_env.fix_problem_index(index)
        gym_env.env.seed(0)
        gym_env.reset()
        env = PDDLGymEnv(env_name, gym_env)
    elif suite == 'planiverse':
        from planiverse.simulator.simulator import Simulator
        factory = _PLANIVERSE_FACTORIES.get(env_name)
        if factory is None:
            raise ValueError(f'unknown planiverse environment {env_name!r}')
        raw = factory()
        raw.fix_index(index)
        raw.reset()
        env = Simulator(raw)
    else:
        raise ValueError(f'unknown suite {suite!r}')

    return env, build_dimensions(env, env_name, dimension_names)


def _planiverse_puzznic():
    from planiverse.problems.retro_games.puzznic import PuzznicGame
    return PuzznicGame()


def _planiverse_nasim():
    from planiverse.problems.real_world_problems.cyber_security_network_attack.network_attack import EnvNASim
    return EnvNASim()


_PLANIVERSE_FACTORIES = {
    'puzznic': _planiverse_puzznic,
    'nasim': _planiverse_nasim,
}


def build_dimensions(env, env_name: str, dimension_names: List[str]):
    from behaviour_planning_ltl.bss.features.cost_bound import CostBoundTreeSearch
    from behaviour_planning_ltl.bss.features.goal_predicate_ordering import (
        GoalPredicatesOrderingTreeSearch,
    )
    from behaviour_planning_ltl.bss.features.resources import ResourcesTreeSearch

    dimensions = []
    for name in dimension_names:
        if name == 'cost':
            dimensions.append(CostBoundTreeSearch({'env': env}))
        elif name == 'goal-ordering':
            dimensions.append(GoalPredicatesOrderingTreeSearch({'env': env}))
        elif name == 'resources':
            wanted = DEFAULT_RESOURCE_OBJECTS.get(env_name, [])
            init_state, _ = env.reset()
            objects = [o for o in getattr(init_state, 'objects', []) if str(o) in wanted]
            dimensions.append(ResourcesTreeSearch({'env': env, 'resourceslist': objects}))
        else:
            raise ValueError(f'unknown dimension {name!r} '
                             "(expected 'cost', 'goal-ordering' or 'resources')")
    return dimensions


def solve_pair(args, build_environment: Optional[Callable] = None) -> int:
    """Entry point for ``ltlbench solve``. Always writes a result file.

    `build_environment` is injectable so the harness itself is testable without
    pddlgym: the default resolves real suites.
    """
    started_wall = time.time()
    started = time.monotonic()

    for attribute in ('planner_cfg', 'results_dir', 'errors_dir'):
        value = getattr(args, attribute, None)
        if value:
            setattr(args, attribute, os.path.abspath(os.path.expanduser(value)))

    with open(args.planner_cfg) as handle:
        planner_cfg = json.load(handle)
    tag = planner_cfg.get('planner-tag') or os.path.splitext(os.path.basename(args.planner_cfg))[0]

    slug = _slug(args.task_id)
    os.makedirs(args.results_dir, exist_ok=True)
    result_file = os.path.join(args.results_dir, f'{slug}.json')
    marker_file = os.path.join(args.results_dir, f'{slug}.running')

    result: Dict[str, Any] = {
        'task': {
            'task-id': args.task_id,
            'suite': args.suite,
            'env': args.env,
            'index': args.index,
        },
        'planner': {
            'tag': tag,
            'planner': planner_cfg.get('planner', 'fbi-ltl'),
            'k': planner_cfg.get('k', 5),
            'dimensions': planner_cfg.get('dimensions', []),
            'search-configuration': planner_cfg.get('search-configuration', {}),
            'config-file': os.path.abspath(args.planner_cfg),
        },
        'limits': {'time-seconds': args.time_limit, 'memory-mb': args.memory_limit},
        'run': {
            'host': socket.gethostname(),
            'pid': os.getpid(),
            'started': started_wall,
            'slurm-job-id': os.environ.get('SLURM_JOB_ID'),
            'slurm-array-task-id': os.environ.get('SLURM_ARRAY_TASK_ID'),
            'python': platform.python_version(),
        },
        'status': ERROR,
        'timings': {},
        'plans': [],
        'metrics': {},
        'logs': [],
    }

    _write_marker(marker_file, result)
    _install_limits(args.time_limit, args.memory_limit)

    planner = None
    try:
        from behaviour_planning_ltl.bss.behaviour_diversity_count import BehaviourDiversityCount
        from behaviour_planning_ltl.bss.search_configuration import SearchConfiguration
        from behaviour_planning_ltl.fbi.planner import ForbiddenBehaviorLTLPlanner

        build = build_environment or build_environment_and_dimensions
        setup_start = time.monotonic()
        env, dimensions = build(args.suite, args.env, args.index,
                                planner_cfg.get('dimensions', []))
        result['timings']['setup-seconds'] = time.monotonic() - setup_start

        config = SearchConfiguration(**planner_cfg.get('search-configuration', {}))
        naive = 'naive' in result['planner']['planner']
        planner = ForbiddenBehaviorLTLPlanner(env, [] if naive else dimensions, config=config)
        if args.time_limit and args.time_limit > 0:
            elapsed = time.monotonic() - started
            planner.solver_timeout = max(1, int(args.time_limit - elapsed))

        solve_start = time.monotonic()
        try:
            plans = planner.plan(int(planner_cfg.get('k', 5)))
            result['status'] = SOLVED if plans else NO_PLANS
        except TimeoutError as timeout:
            plans = planner.plan_set  # found-so-far survives the raise
            result['status'] = TIMEOUT
            result['logs'].append(f'TimeoutError: {timeout}')
        result['timings']['solve-seconds'] = time.monotonic() - solve_start

        _record_plans(result, env, planner, plans, dimensions, BehaviourDiversityCount)

    except _LimitReached as limit:
        result['status'] = limit.status
        result['logs'].append(limit.detail)
        _salvage_partial_plans(result, planner)
    except MemoryError:
        result['status'] = MEMOUT
        result['logs'].append(f'MemoryError under a {args.memory_limit}MB limit.')
    except Exception as error:  # noqa: BLE001 -- reported, not swallowed
        result['status'] = ERROR
        result['error'] = {'type': type(error).__name__, 'message': str(error)}
        result['logs'].append(f'{type(error).__name__}: {error}')
        _dump_traceback(args, tag, slug)

    signal.alarm(0)
    result['timings']['total-seconds'] = time.monotonic() - started
    result['run']['max-rss-mb'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024
    with open(result_file, 'w') as handle:
        json.dump(result, handle, indent=2)
        handle.write('\n')
    if os.path.exists(marker_file):
        os.remove(marker_file)
    print(f'{tag} :: {args.task_id} :: {result["status"]} '
          f'({result["timings"]["total-seconds"]:.1f}s)')
    return 0


def _record_plans(result, env, planner, plans, dimensions, BehaviourDiversityCount) -> None:
    plans = list(plans)
    result['plans'] = [
        {
            'actions': [str(a) for a in plan.actions],
            'length': len(plan.actions),
            'behaviour': getattr(plan, 'behaviour', None),
        }
        for plan in plans
    ]
    stats = planner.statistics()
    diversity = BehaviourDiversityCount(env, plans, dimensions).count() if plans else 0
    result['metrics'] = {
        'plans-found': len(plans),
        'behaviour-diversity-count': diversity,
        'behaviours-forbidden': stats['behaviours-found'],
        'simulator-calls': stats['simulator-calls'],
        'simulator-calls-per-behaviour': stats['simulator-calls-per-behaviour'],
        'plans-per-budget': _plans_per_budget(stats),
        'discovery-log': stats['discovery-log'],
    }


def _salvage_partial_plans(result, planner) -> None:
    """The SIGALRM backstop fired outside the search loop: still report what exists."""
    if planner is None:
        return
    try:
        result['plans'] = [
            {
                'actions': [str(a) for a in plan.actions],
                'length': len(plan.actions),
                'behaviour': getattr(plan, 'behaviour', None),
            }
            for plan in planner.plan_set
        ]
        stats = planner.statistics()
        result['metrics'] = {
            'plans-found': len(result['plans']),
            'behaviours-forbidden': stats['behaviours-found'],
            'simulator-calls': stats['simulator-calls'],
            'simulator-calls-per-behaviour': stats['simulator-calls-per-behaviour'],
            'plans-per-budget': _plans_per_budget(stats),
            'discovery-log': stats['discovery-log'],
        }
    except Exception:  # noqa: BLE001 -- salvage must never mask the real status
        pass


def _plans_per_budget(stats: Dict[str, Any]) -> Dict[str, List]:
    """Plans found within fractions of the simulator calls actually spent — the
    'plans per budget' number the brief asks to report alongside diversity."""
    total = stats['simulator-calls']
    log = stats['discovery-log']
    curve = []
    for fraction in BUDGET_FRACTIONS:
        budget = int(total * fraction)
        curve.append(sum(1 for calls, kind in log if kind == 'plan' and calls <= budget))
    return {'fractions': list(BUDGET_FRACTIONS), 'budgets': [int(total * f) for f in BUDGET_FRACTIONS],
            'plans': curve}


def _write_marker(marker_file: str, result: Dict[str, Any]) -> None:
    with open(marker_file, 'w') as handle:
        json.dump({'task': result['task'], 'planner': result['planner']['tag'],
                   'run': result['run']}, handle, indent=2)


def _dump_traceback(args, tag: str, slug: str) -> None:
    errors_dir = getattr(args, 'errors_dir', None)
    if not errors_dir:
        return
    os.makedirs(errors_dir, exist_ok=True)
    with open(os.path.join(errors_dir, f'{tag}__{slug}.txt'), 'w') as handle:
        handle.write(traceback.format_exc())
