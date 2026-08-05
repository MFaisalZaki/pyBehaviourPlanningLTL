"""Run one (planner, task) pair and dump a JSON result.

This is the only stage that imports ``behaviour_planning_ltl`` (and, per track,
pddlgym/planiverse), and the only one that runs on a compute node.

It enforces its *own* time and memory limits, a little under the ones the
scheduler was given — that is the point of the headroom in the experiment
config. The planner's ``solver_timeout`` is set slightly inside the runner's
alarm, so a task that runs out of time comes back as a ``TIMEOUT`` row **with
the plans found so far** (they stay on ``planner.plan_set``), not as a missing
file and a line in the slurm accounting log.
"""

from __future__ import annotations

import json
import os
import platform
import re
import resource
import signal
import socket
import sys
import time
import traceback
from typing import Any, Dict, List, Optional

# Statuses this harness reports.
SOLVED = 'SOLVED'          # at least one plan came back
NOPLANS = 'NOPLANS'        # the search exhausted the space and found nothing —
                           # a legitimate answer, not a failure (see docs/05)
TIMEOUT = 'TIMEOUT'
MEMOUT = 'MEMOUT'
UNSUPPORTED = 'UNSUPPORTED'  # the track's dependencies are not installed here
ERROR = 'ERROR'
KILLED = 'KILLED'          # marker left behind by a job the scheduler killed
MISSING = 'MISSING'        # assigned by analyze, never written by the runner


class _LimitReached(Exception):
    def __init__(self, status: str, detail: str):
        super().__init__(detail)
        self.status = status
        self.detail = detail


def solve(args) -> int:
    """Entry point for ``ltlbench solve``. Always writes a result file."""
    started_wall = time.time()
    started = time.monotonic()

    for attribute in ('planner_cfg', 'results_dir', 'errors_dir'):
        value = getattr(args, attribute, None)
        if value:
            setattr(args, attribute, os.path.abspath(os.path.expanduser(value)))

    from .config import PlannerConfig
    planner_cfg = PlannerConfig.from_file(args.planner_cfg)

    slug = _slug(args.task_id)
    os.makedirs(args.results_dir, exist_ok=True)
    result_file = os.path.join(args.results_dir, f'{slug}.json')
    marker_file = os.path.join(args.results_dir, f'{slug}.running')

    result: Dict[str, Any] = {
        'task': {
            'task-id': args.task_id,
            'envname': args.envname,
            'index': args.index,
            'track': args.track,
        },
        'planner': {
            'tag': planner_cfg.tag,
            'planner': planner_cfg.planner,
            'k': planner_cfg.k,
            'search-config': planner_cfg.search_config,
            'config-file': planner_cfg.path,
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
        'diversity-scores': {},
        'search-effort': {},
        'logs': [],
    }

    _write_marker(marker_file, result)
    _install_limits(args.time_limit, args.memory_limit)

    planner = None
    env = None
    dimensions: List[Any] = []
    try:
        from behaviour_planning_ltl.bss.search_config import SearchConfig

        try:
            from .envs import make_env
            build_start = time.monotonic()
            env, dimensions = make_env(args.envname, args.index, args.track,
                                       resources_dimension=planner_cfg.resources_dimension)
            result['timings']['build-seconds'] = time.monotonic() - build_start
        except ImportError as error:
            # pddlgym/planiverse not installed on this node: out of scope here,
            # not a crash — mirrors aspbench's UNSUPPORTED.
            result['status'] = UNSUPPORTED
            result['logs'].append(f'{args.track} track dependencies unavailable: {error}')
            return _finish(result, result_file, marker_file, started)

        from behaviour_planning_ltl.fbi.planner import ForbiddenBehaviorLTLPlanner

        config = SearchConfig(**planner_cfg.search_config)
        features = [] if planner_cfg.planner == 'fbi-ltl-naive' else dimensions
        planner = ForbiddenBehaviorLTLPlanner(env, features, config=config)
        planner.solver_timeout = _remaining_seconds(args.time_limit, started)

        solve_start = time.monotonic()
        try:
            plans = planner.plan(planner_cfg.k)
        except TimeoutError:
            plans = planner.plan_set   # whatever was found in time
            result['status'] = TIMEOUT
            result['logs'].append('Planner hit the solver_timeout deadline.')
        result['timings']['solve-seconds'] = time.monotonic() - solve_start

        _record_plans(result, env, dimensions, plans, planner)
        if result['status'] not in (TIMEOUT,):
            result['status'] = SOLVED if plans else NOPLANS

    except _LimitReached as limit:
        result['status'] = limit.status
        result['logs'].append(limit.detail)
        _salvage_partial(result, env, dimensions, planner)
    except MemoryError:
        result['status'] = MEMOUT
        result['logs'].append(f'MemoryError under a {args.memory_limit}MB limit.')
    except Exception as error:  # noqa: BLE001 — reported, not swallowed
        result['status'] = ERROR
        result['error'] = {'type': type(error).__name__, 'message': str(error)}
        result['logs'].append(f'{type(error).__name__}: {error}')
        _dump_traceback(args, planner_cfg.tag, slug, error)

    return _finish(result, result_file, marker_file, started)


def _record_plans(result: Dict[str, Any], env, dimensions, plans, planner) -> None:
    """Plans, the diversity count, validation, and the search-effort metrics."""
    plans = sorted(plans, key=lambda p: (len(p.actions), str(getattr(p, 'behaviour', ''))))
    result['plans'] = [
        {'actions': [str(a) for a in plan.actions],
         'behaviour': getattr(plan, 'behaviour', None),
         'length': len(plan.actions),
         'validated': _validate(env, plan, result)}
        for plan in plans
    ]

    behaviours = {getattr(p, 'behaviour', None) for p in plans if getattr(p, 'behaviour', None)}
    diversity = {'behaviour-count': len(behaviours)}
    if dimensions and plans:
        # The paper's metric, recomputed independently of the planner's own labels.
        try:
            from behaviour_planning_ltl.bss.behaviour_diversity_count import BehaviourDiversityCount
            diversity['behaviour-diversity-count'] = BehaviourDiversityCount(
                env, list(plans), dimensions).count()
        except Exception as error:  # noqa: BLE001
            result['logs'].append(
                f'BehaviourDiversityCount unavailable: {type(error).__name__}: {error}')
    result['diversity-scores'] = diversity

    metrics = planner.metrics() if planner is not None else {}
    result['search-effort'] = {
        'simulator-calls': metrics.get('simulator_calls'),
        'simulator-calls-per-behaviour': metrics.get('simulator_calls_per_behaviour'),
        'plans-per-1k-simulator-calls': metrics.get('plans_per_1k_simulator_calls'),
        'searches': metrics.get('searches'),
        'expanded': metrics.get('expanded'),
        'generated': metrics.get('generated'),
        'wall-time-seconds': metrics.get('wall_time_seconds'),
    }


def _salvage_partial(result: Dict[str, Any], env, dimensions, planner) -> None:
    """A limit fired mid-solve: record whatever the planner had found."""
    if planner is None:
        return
    try:
        _record_plans(result, env, dimensions, planner.plan_set, planner)
    except Exception:  # noqa: BLE001 — salvage is best effort by definition
        pass


def _validate(env, plan, result: Dict[str, Any]) -> Optional[bool]:
    """Replay the plan on the simulator and check the goal.

    The coverage table only trusts validated plans — same stance as aspbench."""
    try:
        env.reset()
        trace = env.simulate(plan.actions)
        return bool(env.is_goal(trace[-1]))
    except Exception as error:  # noqa: BLE001
        result['logs'].append(f'Validation unavailable: {type(error).__name__}: {error}')
        return None


# ----------------------------------------------------------------------
# Limits (the aspbench pattern: alarm + address-space cap + kill signals)
# ----------------------------------------------------------------------

def _install_limits(time_limit: Optional[int], memory_limit: Optional[int]) -> None:
    for signame, status, detail in (
        ('SIGALRM', TIMEOUT, 'Hit the task time limit.'),
        ('SIGTERM', KILLED, 'Received SIGTERM (scheduler cancellation).'),
        ('SIGXCPU', TIMEOUT, 'Received SIGXCPU (CPU limit).'),
        ('SIGUSR1', KILLED, 'Received SIGUSR1 (slurm --signal warning).'),
    ):
        signum = getattr(signal, signame, None)
        if signum is None:
            continue
        try:
            signal.signal(signum, _make_handler(status, detail))
        except (ValueError, OSError):
            pass

    if time_limit and time_limit > 0:
        signal.alarm(int(time_limit))

    if memory_limit and memory_limit > 0:
        limit_bytes = int(memory_limit) * 1024 * 1024
        for limit_name in ('RLIMIT_AS', 'RLIMIT_DATA'):
            rlimit = getattr(resource, limit_name, None)
            if rlimit is None:
                continue
            try:
                soft, hard = resource.getrlimit(rlimit)
                capped = limit_bytes if hard in (resource.RLIM_INFINITY, -1) else min(limit_bytes, hard)
                resource.setrlimit(rlimit, (capped, hard))
                break
            except (ValueError, OSError):
                continue


def _make_handler(status: str, detail: str):
    def handler(signum, frame):  # noqa: ARG001
        raise _LimitReached(status, detail)
    return handler


def _remaining_seconds(time_limit: Optional[int], started: float) -> Optional[float]:
    """The planner's own deadline sits slightly inside the runner's alarm, so
    TimeoutError (with partial plans) wins the race against SIGALRM."""
    if not time_limit or time_limit <= 0:
        return None
    return max(1.0, time_limit - (time.monotonic() - started) - 2.0)


def _peak_memory_mb() -> float:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    divisor = 1024.0 * 1024.0 if sys.platform == 'darwin' else 1024.0
    return round(peak / divisor, 2)


# ----------------------------------------------------------------------
# Result files (atomic writes + the KILLED breadcrumb)
# ----------------------------------------------------------------------

def _finish(result: Dict[str, Any], result_file: str, marker_file: str, started: float) -> int:
    signal.alarm(0)
    result['timings']['total-seconds'] = time.monotonic() - started
    result['peak-memory-mb'] = _peak_memory_mb()
    _write_json(result_file, result)
    if os.path.exists(marker_file):
        try:
            os.remove(marker_file)
        except OSError:
            pass
    plans = len(result.get('plans') or [])
    behaviours = (result.get('diversity-scores') or {}).get('behaviour-count', 0)
    print(f"{result['status']:<12} {result['task']['task-id']} "
          f"[{plans} plans / {behaviours} behaviours, "
          f"{result['timings']['total-seconds']:.1f}s] -> {result_file}")
    # Exit 0 whatever happened: a recorded TIMEOUT is a successful measurement.
    return 0


def _write_json(path: str, payload: Dict[str, Any]) -> None:
    """Write atomically, so a kill mid-write cannot leave truncated JSON."""
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    tmp = f'{path}.tmp.{os.getpid()}'
    with open(tmp, 'w') as handle:
        json.dump(payload, handle, indent=2, default=str)
    os.replace(tmp, path)


def _write_marker(path: str, result: Dict[str, Any]) -> None:
    """If the scheduler kills the job hard enough that nothing else runs, the
    marker survives without a result next to it and ``analyze`` counts the pair
    as KILLED instead of silently dropping it."""
    try:
        _write_json(path, {'task': result['task'], 'planner': result['planner'],
                           'run': result['run'], 'limits': result['limits']})
    except OSError:
        pass


def _dump_traceback(args, tag: str, slug: str, error: Exception) -> None:
    errors_dir = getattr(args, 'errors_dir', None)
    if not errors_dir:
        return
    try:
        os.makedirs(errors_dir, exist_ok=True)
        with open(os.path.join(errors_dir, f'{tag}__{slug}.log'), 'w') as handle:
            handle.write(f'{args.task_id}\n{type(error).__name__}: {error}\n\n')
            handle.write(traceback.format_exc())
    except OSError:
        pass


def _slug(task_id: str) -> str:
    return re.sub(r'[^A-Za-z0-9._-]+', '_', task_id)
