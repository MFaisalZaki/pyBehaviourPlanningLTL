"""Environment construction for ``solve``: envname -> (env, dimensions).

The pddlgym and planiverse branches mirror ``paper_experiments/run-benchmark.py``
(the dimensions per environment are part of the experimental setup, so the
harness must build the same ones); the toy branch is the harness's own.
"""

from __future__ import annotations

# The resource objects per environment, as in paper_experiments/run-benchmark.py.
# Only used when a planner configuration sets "resources-dimension": true.
ENV_RESOURCE_OBJECTS = {
    "PDDLEnvGripper-v0": ["right:default", "left:default"],
    "PDDLEnvEasygripper-v0": ["left:gripper", "right:gripper"],
    "PDDLEnvDepot-v0": ["truck1:truck", "truck0:truck"],
    "PDDLEnvBaking-v0": ["oven-0:oven", "oven-1:oven"],
    "PDDLEnvTravel-v0": [
        "car-3:car", "car-1:car", "plane-1:plane", "plane-6:plane", "plane-2:plane",
        "plane-3:plane", "plane-7:plane", "plane-0:plane", "plane-5:plane",
        "car-2:car", "plane-4:plane", "plane-8:plane",
    ],
    "PDDLEnvMeetpass-v0": ["train1:default", "train2:default"],
}


def make_env(envname: str, index: int, track: str, resources_dimension: bool = False):
    """(env, dimensions) for one task. Imports stay inside the branches so the
    toy track needs nothing beyond the core install."""
    if track == 'toy':
        from .toy_envs import make_toy_env
        return make_toy_env(envname, index)

    if track == 'planiverse':
        return _make_planiverse_env(envname, index)

    if track == 'pddlgym':
        return _make_pddlgym_env(envname, index, resources_dimension)

    raise ValueError(f'unknown track {track!r}')


def _make_pddlgym_env(envname: str, index: int, resources_dimension: bool):
    import pddlgym
    from planiverse.simulator.wrappers.pddlgymenv import PDDLGymEnv

    from behaviour_planning_ltl.bss.features.cost_bound import CostBoundTreeSearch
    from behaviour_planning_ltl.bss.features.goal_predicate_ordering import (
        GoalPredicatesOrderingTreeSearch,
    )

    gym_env = pddlgym.make(envname)
    gym_env.fix_problem_index(index)
    gym_env.env.seed(0)
    gym_env.reset()
    env = PDDLGymEnv(envname, gym_env)
    dimensions = [GoalPredicatesOrderingTreeSearch({'env': env}),
                  CostBoundTreeSearch({'env': env})]

    if resources_dimension and envname in ENV_RESOURCE_OBJECTS:
        from behaviour_planning_ltl.bss.features.resources import ResourcesTreeSearch
        wanted = set(ENV_RESOURCE_OBJECTS[envname])
        init_state, _ = env.reset()
        objects = [o for o in init_state.objects if str(o) in wanted]
        if objects:
            dimensions.append(ResourcesTreeSearch({'env': env, 'resourceslist': objects}))
    return env, dimensions


def _make_planiverse_env(envname: str, index: int):
    """The non-PDDL Planiverse environments, with their paper dimensions.

    Those dimensions live in ``paper_experiments/env_dependent_dims.py``;
    duplicating them here would let the two drift, so the module is imported
    from its home."""
    import os
    import sys

    from planiverse.simulator.simulator import Simulator

    repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    experiments_dir = os.path.join(repo_root, 'paper_experiments')
    if experiments_dir not in sys.path:
        sys.path.insert(0, experiments_dir)
    import env_dependent_dims as dims_module

    if envname == 'puzznic':
        from planiverse.problems.retro_games.puzznic import PuzznicGame
        raw = PuzznicGame()
        dimension_classes = [dims_module.ScoreTreeSearch, dims_module.MatchedBoxesTreeSearch]
    elif envname == 'nasim':
        from planiverse.problems.real_world_problems.cyber_security_network_attack.network_attack import EnvNASim
        raw = EnvNASim()
        dimension_classes = [dims_module.CompromisedHostsTreeSearch]
    elif envname == 'pandemic':
        from planiverse.problems.real_world_problems.epidemic_control.environment import EpiEnv
        raw = EpiEnv(10, 40)
        dimension_classes = [dims_module.InterventionsDeployedTreeSearch,
                             dims_module.InfectionUtilityTreeSearch]
    elif envname == 'mfgrl':
        from planiverse.problems.real_world_problems.manufacturing_environment.mfenv import MfgEnv
        raw = MfgEnv()
        dimension_classes = [dims_module.ManufacturingCostTreeSearch,
                             dims_module.ManufacturingUtilityTreeSearch,
                             dims_module.ManufacturingResourcesTreeSearch]
    elif envname == 'urban_planning':
        from planiverse.problems.real_world_problems.urban_planning.environment import UrbanPlanningEnv
        raw = UrbanPlanningEnv(horizon=7)
        dimension_classes = [dims_module.SustainabilityTreeSearch,
                             dims_module.DiversityTreeSearch]
    else:
        raise ValueError(f'unknown planiverse environment: {envname!r}')

    raw.fix_index(index)
    raw.reset()
    env = Simulator(raw)
    return env, [cls({'env': env}) for cls in dimension_classes]
