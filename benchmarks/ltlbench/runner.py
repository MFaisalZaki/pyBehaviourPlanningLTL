"""Run one (planner-configuration, task) pair and dump a JSON result.

The only stage that imports behaviour_planning_ltl (and, for the non-toy
suites, pddlgym / planiverse), and the only one that runs on a compute node.

Limits are enforced twice, as in aspbench: the runner arms its own alarm and
address-space limit a little under what the scheduler was given, so running
out of time or memory comes back as a TIMEOUT/MEMOUT row — with the plans
found so far — rather than as a missing file and a line in the accounting
log. The scheduler stays the backstop for what the process cannot catch.
"""

from __future__ import annotations

import json
import os
import platform
import signal
import socket
import time
import traceback
from typing import Any, Dict, Optional

SOLVED = 'SOLVED'          # at least one plan came back
NO_PLANS = 'NO_PLANS'      # the search exhausted honestly: nothing to find
TIMEOUT = 'TIMEOUT'
MEMOUT = 'MEMOUT'
ERROR = 'ERROR'
KILLED = 'KILLED'          # marker left behind by a job the scheduler killed


class _LimitReached(Exception):
    def __init__(self, status: str, detail: str):
        super().__init__(detail)
        self.status = status
        self.detail = detail


def solve(args) -> int:
    """Entry point for `ltlbench solve`. Always writes a result file."""
    started_wall = time.time()
    started = time.monotonic()

    for attribute in ('planner_cfg', 'results_dir', 'errors_dir'):
        value = getattr(args, attribute, None)
        if value:
            setattr(args, attribute, os.path.abspath(os.path.expanduser(value)))

    from .config import PlannerConfig
    planner_cfg = PlannerConfig.from_file(args.planner_cfg)

    slug = args.task_id.replace('/', '_')
    os.makedirs(args.results_dir, exist_ok=True)
    result_file = os.path.join(args.results_dir, f'{slug}.json')
    marker_file = os.path.join(args.results_dir, f'{slug}.running')

    result: Dict[str, Any] = {
        'task': {'task-id': args.task_id, 'suite': args.suite,
                 'domain': args.domain, 'instance': args.instance},
        'planner': {'tag': planner_cfg.tag,
                    'search-config': planner_cfg.search_config,
                    'k': planner_cfg.k,
                    'dimensions': planner_cfg.dimensions,
                    'config-file': args.planner_cfg},
        'limits': {'time-seconds': args.time_limit, 'memory-mb': args.memory_limit},
        'run': {'host': socket.gethostname(), 'pid': os.getpid(),
                'started': started_wall,
                'slurm-job-id': os.environ.get('SLURM_JOB_ID'),
                'slurm-array-task-id': os.environ.get('SLURM_ARRAY_TASK_ID'),
                'python': platform.python_version()},
        'status': ERROR,
        'timings': {},
        'plans': [],
        'metrics': {},
        'logs': [],
    }

    _write_marker(marker_file, result)
    _install_limits(args.time_limit, args.memory_limit)

    try:
        payload = _run_planner(args, planner_cfg, result)
        result.update(payload)
    except _LimitReached as limit:
        result['status'] = limit.status
        result['logs'].append(limit.detail)
    except TimeoutError as exc:
        # The planner's own solver_timeout fired first (it is set slightly
        # under the runner's alarm precisely so this branch reports it).
        result['status'] = TIMEOUT
        result['logs'].append(f'solver timeout: {exc}')
    except MemoryError:
        result['status'] = MEMOUT
        result['logs'].append('MemoryError')
    except Exception:
        result['status'] = ERROR
        result['logs'].append(traceback.format_exc())
        if args.errors_dir:
            os.makedirs(args.errors_dir, exist_ok=True)
            with open(os.path.join(args.errors_dir, f'{slug}.log'), 'w') as handle:
                handle.write(traceback.format_exc())
    finally:
        signal.alarm(0)
        result['timings']['total-seconds'] = time.monotonic() - started
        with open(result_file, 'w') as handle:
            json.dump(result, handle, indent=2)
            handle.write('\n')
        if os.path.exists(marker_file):
            os.remove(marker_file)

    print(f'{args.task_id}: {result["status"]} '
          f'({result["metrics"].get("behaviour-count", 0)} behaviours, '
          f'{result["timings"]["total-seconds"]:.1f}s)')
    return 0


def _run_planner(args, planner_cfg, result) -> Dict[str, Any]:
    from behaviour_planning_ltl.bss.behaviour_diversity_count import BehaviourDiversityCount
    from behaviour_planning_ltl.bss.search_config import SearchConfig
    from behaviour_planning_ltl.fbi.planner import ForbiddenBehaviorLTLPlanner

    from .envs import build_environment

    build_started = time.monotonic()
    env, dimensions = build_environment(args.suite, args.domain, int(args.instance))
    result['timings']['build-seconds'] = time.monotonic() - build_started

    config = SearchConfig(**planner_cfg.search_config)
    planner = ForbiddenBehaviorLTLPlanner(
        env, [] if planner_cfg.dimensions == 'naive' else dimensions, config=config)
    # A margin under the runner's alarm, so the planner's TimeoutError (which
    # keeps the plans found so far) wins the race against the hard signal.
    if args.time_limit:
        planner.solver_timeout = max(1, args.time_limit - 10)

    solve_started = time.monotonic()
    status = SOLVED
    try:
        plans = planner.plan(planner_cfg.k)
    except TimeoutError:
        status = TIMEOUT
        plans = planner.plan_set
    result['timings']['solve-seconds'] = time.monotonic() - solve_started

    counter = BehaviourDiversityCount(env, plans, dimensions)
    behaviour_count = counter.count()
    statistics = planner.statistics()

    if status == SOLVED and not plans:
        status = NO_PLANS

    return {
        'status': status,
        'plans': ['->'.join(map(str, plan.actions)) + f'\n;behaviour: {plan.behaviour}'
                  for plan in counter.planslist],
        'metrics': {
            # BehaviourDiversityCount, recomputed over the returned plans —
            # the same score the paper experiments record.
            'behaviour-count': behaviour_count,
            'plans-found': len(plans),
            'plan-lengths': sorted(len(plan.actions) for plan in plans),
            # Search effort: expansions are env.successors() calls.
            'expansions': statistics.get('expansions', 0),
            'nodes-generated': statistics.get('generated', 0),
            'expansions-per-behaviour': statistics.get('expansions_per_behaviour'),
            'plans-per-1000-expansions': statistics.get('plans_per_1000_expansions'),
            'planner-wall-clock-seconds': statistics.get('wall_clock_seconds'),
        },
    }


def _install_limits(time_limit: Optional[int], memory_limit_mb: Optional[int]) -> None:
    if time_limit:
        def on_alarm(signum, frame):
            raise _LimitReached(TIMEOUT, f'hard alarm after {time_limit}s')
        signal.signal(signal.SIGALRM, on_alarm)
        signal.alarm(int(time_limit))
    if memory_limit_mb:
        try:
            import resource
            limit = int(memory_limit_mb) * 1024 * 1024
            resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
        except (ImportError, ValueError, OSError):
            pass  # not available on this platform; slurm remains the backstop


def _write_marker(marker_file: str, result: Dict[str, Any]) -> None:
    with open(marker_file, 'w') as handle:
        json.dump({'task': result['task'], 'planner': result['planner'],
                   'run': result['run']}, handle, indent=2)
        handle.write('\n')
