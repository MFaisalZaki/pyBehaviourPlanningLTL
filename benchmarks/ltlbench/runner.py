"""Run one (planner, task) pair under time/memory limits and record a result JSON.

The only module in the harness that imports behaviour_planning_ltl (and, per track,
pddlgym / planiverse). Limits are enforced in-process — signal.alarm plus rlimits — so
the run reports TIMEOUT/MEMOUT itself rather than vanishing when the scheduler kills
it; slurm gets the same limits plus headroom. A result file is always written and the
process always exits 0: a recorded TIMEOUT is a successful measurement.

Statuses (harness-owned): SOLVED (>= 1 plan), UNSOLVABLE (search exhausted, 0 plans),
TIMEOUT, MEMOUT, ERROR — plus KILLED/MISSING synthesized by the analyzer from stale
.running markers and absent results.
"""

import json
import os
import platform
import resource
import signal
import socket
import sys
import time
import traceback
from pathlib import Path


class _LimitReached(Exception):
    def __init__(self, status):
        self.status = status


def _arm_limits(time_limit, memory_limit_mb):
    def on_alarm(signum, frame):
        raise _LimitReached("TIMEOUT")

    def on_term(signum, frame):
        raise _LimitReached("KILLED")

    signal.signal(signal.SIGALRM, on_alarm)
    for sig in (signal.SIGTERM, signal.SIGXCPU, signal.SIGUSR1):
        try:
            signal.signal(sig, on_term)
        except (OSError, ValueError):
            pass
    signal.alarm(max(int(time_limit), 1))
    limit_bytes = int(memory_limit_mb) * 1024 * 1024
    for rlimit in (resource.RLIMIT_AS, resource.RLIMIT_DATA):
        try:
            resource.setrlimit(rlimit, (limit_bytes, limit_bytes))
        except (ValueError, OSError):
            pass


def _build_builtin(domain, instance, search_config):
    from ltlbench import builtin_envs

    env = builtin_envs.build(domain)
    dims = builtin_envs.build_dimensions(domain, env)
    return env, dims


def _build_pddlgym(domain, instance, search_config):
    import warnings

    warnings.filterwarnings("ignore")
    import pddlgym
    from planiverse.simulator.wrappers.pddlgymenv import PDDLGymEnv

    from behaviour_planning_ltl.bss.features.cost_bound import CostBoundTreeSearch
    from behaviour_planning_ltl.bss.features.goal_predicate_ordering import GoalPredicatesOrderingTreeSearch

    gym_env = pddlgym.make(domain)
    gym_env.fix_problem_index(int(instance))
    gym_env.env.seed(0)
    gym_env.reset()
    env = PDDLGymEnv(domain, gym_env)
    # Goal ordering + cost, and nothing else: run-benchmark.py's pddlgym branch builds
    # exactly these two. It also defines get_resources_env(), but never calls it on this
    # branch — adding a resources dimension here would change every behaviour count and
    # make the numbers incomparable with the paper's. tasks.PDDLGYM_RESOURCES keeps the
    # object map for anyone who wants that as a separate experiment.
    return env, [GoalPredicatesOrderingTreeSearch({"env": env}), CostBoundTreeSearch({"env": env})]


def _build_planiverse(domain, instance, search_config):
    # Mirrors paper_experiments/run-benchmark.py: planiverse environments carry their
    # own dimension classes (paper_experiments/env_dependent_dims.py). The file has a
    # dash in its name, so it is loaded by path.
    import importlib.util

    experiments_dir = Path(__file__).resolve().parents[2] / "paper_experiments"
    sys.path.insert(0, str(experiments_dir))  # for its `from env_dependent_dims import ...`
    spec = importlib.util.spec_from_file_location("ltlbench_paper_runner", experiments_dir / "run-benchmark.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.get_env_and_dims(domain, int(instance))


_BUILDERS = {"builtin": _build_builtin, "pddlgym": _build_pddlgym, "planiverse": _build_planiverse}


def _atomic_write(path, payload):
    path = Path(path)
    tmp = path.with_suffix(f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2, default=str) + "\n")
    os.replace(tmp, path)


def solve(args):
    from ltlbench.config import PlannerConfig
    from ltlbench.generator import slug_of

    planner_cfg = PlannerConfig.load(args.planner_cfg)
    # k comes from the sweep, not the configuration file: the same configuration is run
    # once per k, and the results directory the generator hands us is already k-specific.
    k = args.k if getattr(args, "k", None) else (planner_cfg.k_values or [5])[0]
    track, domain, instance = args.task_id.split(":", 2)
    results_dir = Path(args.results_dir)
    errors_dir = Path(args.errors_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    errors_dir.mkdir(parents=True, exist_ok=True)
    result_path = results_dir / f"{slug_of(args.task_id)}.json"
    if args.skip_existing and result_path.exists():
        print(f"skip (exists): {result_path}")
        return 0
    marker = results_dir / f"{slug_of(args.task_id)}.running"
    marker.write_text(str(os.getpid()))

    payload = {
        "task": {"task-id": args.task_id, "track": track, "domain": domain, "instance": instance},
        "planner": {
            "tag": planner_cfg.tag,
            "planner": planner_cfg.planner,
            "k": k,
            "search-config": planner_cfg.search_config,
            "config-file": str(args.planner_cfg),
        },
        "limits": {"time-seconds": args.time_limit, "memory-mb": args.memory_limit},
        "run": {
            "host": socket.gethostname(),
            "pid": os.getpid(),
            "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "python": platform.python_version(),
            "slurm-job-id": os.environ.get("SLURM_JOB_ID"),
            "slurm-array-task-id": os.environ.get("SLURM_ARRAY_TASK_ID"),
        },
        "status": "ERROR",
        "timings": {},
        "metrics": {},
        "plans": [],
        "logs": [],
    }

    started = time.monotonic()
    _arm_limits(args.time_limit, args.memory_limit)
    try:
        from behaviour_planning_ltl.bss.behaviour_diversity_count import BehaviourDiversityCount
        from behaviour_planning_ltl.bss.search_config import SearchConfig
        from behaviour_planning_ltl.fbi.planner import ForbiddenBehaviorLTLPlanner

        env, dims = _BUILDERS[track](domain, instance, planner_cfg.search_config)
        if planner_cfg.planner == "fbi-ltl-naive":
            planner_dims = []
        else:
            planner_dims = dims
        config = SearchConfig.from_dict(planner_cfg.search_config)
        planner = ForbiddenBehaviorLTLPlanner(env, planner_dims, config=config)
        planner.solver_timeout = max(int(args.time_limit - (time.monotonic() - started)), 1)

        solve_started = time.monotonic()
        try:
            plans = planner.plan(k)
            payload["status"] = "SOLVED" if plans else "UNSOLVABLE"
        except TimeoutError:
            plans = planner.plan_set
            payload["status"] = "SOLVED" if plans else "TIMEOUT"
            payload["logs"].append("planner.solver_timeout hit; partial plan set recorded")
        payload["timings"]["solve-seconds"] = round(time.monotonic() - solve_started, 3)

        # Scored against the full dimension set even for the naive baseline, exactly as
        # the paper experiments do.
        diversity = BehaviourDiversityCount(env, plans, dims)
        behaviour_count = diversity.count() if plans else 0
        report = planner.metrics_report()
        payload["metrics"] = {
            "k-requested": k,
            "plans-found": len(plans),
            "k-satisfied": len(plans) >= k,
            "behaviour-count": behaviour_count,
            "plan-lengths": sorted(len(p.actions) for p in plans),
            "simulator-calls": report["simulator_calls"],
            "simulator-calls-per-behaviour": report["simulator_calls_per_behaviour"],
            "plans-per-1k-simulator-calls": report["plans_per_1k_simulator_calls"],
            "nodes-generated": report["nodes_generated"],
            "searches": report["searches"],
            "peak-memory-mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024,
        }
        payload["plans"] = [
            "->".join(map(str, plan.actions)) + f"\n;behaviour: {plan.behaviour}" for plan in diversity.planslist
        ]
    except _LimitReached as limit:
        payload["status"] = limit.status
        payload["logs"].append(f"limit reached: {limit.status}")
    except MemoryError:
        payload["status"] = "MEMOUT"
    except Exception:
        payload["status"] = "ERROR"
        error_file = errors_dir / f"{planner_cfg.tag}__k{k}__{slug_of(args.task_id)}.log"
        error_file.write_text(traceback.format_exc())
        payload["logs"].append(f"traceback in {error_file}")
    finally:
        signal.alarm(0)
        payload["timings"]["total-seconds"] = round(time.monotonic() - started, 3)
        _atomic_write(result_path, payload)
        marker.unlink(missing_ok=True)
        print(f"{payload['status']}: {args.task_id} [{planner_cfg.tag} k={k}] -> {result_path}")
    return 0
