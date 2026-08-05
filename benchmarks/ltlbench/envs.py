"""Environment + dimension construction per suite.

The pddlgym and planiverse branches mirror
`paper_experiments/run-benchmark.py` (same wrappers, same dimensions, same
per-domain resource objects), so a sweep over this harness measures the same
planner the paper ran. Only `solve` calls this module, keeping every other
stage import-free.
"""

from __future__ import annotations

# The per-domain resource objects run-benchmark.py hardcodes for the paper's
# ResourcesTreeSearch runs; kept verbatim so the dimension tracks the same
# objects here.
RESOURCE_OBJECTS = {
    'PDDLEnvGripper-v0': ['right:default', 'left:default'],
    'PDDLEnvEasygripper-v0': ['left:gripper', 'right:gripper'],
    'PDDLEnvDepot-v0': ['truck1:truck', 'truck0:truck'],
    'PDDLEnvBaking-v0': ['oven-0:oven', 'oven-1:oven'],
    'PDDLEnvTravel-v0': ['car-3:car', 'car-1:car', 'plane-1:plane', 'plane-6:plane',
                         'plane-2:plane', 'plane-3:plane', 'plane-7:plane', 'plane-0:plane',
                         'plane-5:plane', 'car-2:car', 'plane-4:plane', 'plane-8:plane'],
    'PDDLEnvMeetpass-v0': ['train1:default', 'train2:default'],
}


def build_environment(suite: str, domain: str, instance: int):
    """(env, dimensions) for a task. Raises ImportError with a pointed
    message when a suite's optional dependencies are missing."""
    if suite == 'toy':
        from . import toy_envs
        return toy_envs.build(domain, instance)
    if suite == 'pddlgym':
        return _build_pddlgym(domain, instance)
    if suite == 'planiverse':
        return _build_planiverse(domain, instance)
    raise ValueError(f'unknown suite: {suite}')


def _build_pddlgym(domain: str, instance: int):
    try:
        import warnings
        warnings.filterwarnings('ignore')
        import pddlgym
        from planiverse.simulator.wrappers.pddlgymenv import PDDLGymEnv
    except ImportError as exc:
        raise ImportError(
            f'the pddlgym suite needs pddlgym and planiverse (pip install ".[pddlgym]" '
            f'and the --no-deps Planiverse install from the README): {exc}') from exc

    from behaviour_planning_ltl.bss.features.cost_bound import CostBoundTreeSearch
    from behaviour_planning_ltl.bss.features.goal_predicate_ordering import (
        GoalPredicatesOrderingTreeSearch,
    )

    gym_env = pddlgym.make(domain)
    gym_env.fix_problem_index(instance)
    gym_env.env.seed(0)
    gym_env.reset()
    env = PDDLGymEnv(domain, gym_env)
    dimensions = [GoalPredicatesOrderingTreeSearch({'env': env}),
                  CostBoundTreeSearch({'env': env})]
    return env, dimensions


def _build_planiverse(domain: str, instance: int):
    try:
        from planiverse.simulator.simulator import Simulator
    except ImportError as exc:
        raise ImportError(
            f'the planiverse suite needs the full Planiverse stack (see README): {exc}') from exc

    import importlib
    import sys

    # The paper's environment-specific dimensions live beside the runner
    # script; reuse them rather than duplicating.
    from pathlib import Path
    paper_experiments = str(Path(__file__).resolve().parents[2] / 'paper_experiments')
    if paper_experiments not in sys.path:
        sys.path.insert(0, paper_experiments)
    dims_module = importlib.import_module('env_dependent_dims')

    builders = {
        'puzznic': ('planiverse.problems.retro_games.puzznic', 'PuzznicGame',
                    ['ScoreTreeSearch', 'MatchedBoxesTreeSearch']),
        'nasim': ('planiverse.problems.real_world_problems.cyber_security_network_attack.network_attack',
                  'EnvNASim', ['CompromisedHostsTreeSearch']),
        'pandemic': ('planiverse.problems.real_world_problems.epidemic_control.environment',
                     'EpiEnv', ['InterventionsDeployedTreeSearch', 'InfectionUtilityTreeSearch']),
        'mfgrl': ('planiverse.problems.real_world_problems.manufacturing_environment.mfenv',
                  'MfgEnv', ['ManufacturingCostTreeSearch', 'ManufacturingUtilityTreeSearch',
                             'ManufacturingResourcesTreeSearch']),
        'urban_planning': ('planiverse.problems.real_world_problems.urban_planning.environment',
                           'UrbanPlanningEnv', ['SustainabilityTreeSearch', 'DiversityTreeSearch']),
    }
    if domain not in builders:
        raise ValueError(f'unknown planiverse domain: {domain}')
    module_name, class_name, dimension_names = builders[domain]
    module = importlib.import_module(module_name)
    if domain == 'pandemic':
        raw_env = getattr(module, class_name)(10, 40)
    elif domain == 'urban_planning':
        raw_env = getattr(module, class_name)(horizon=7)
    else:
        raw_env = getattr(module, class_name)()
    raw_env.fix_index(instance)
    raw_env.reset()
    env = Simulator(raw_env)
    dimensions = [getattr(dims_module, name)({'env': env}) for name in dimension_names]
    return env, dimensions
