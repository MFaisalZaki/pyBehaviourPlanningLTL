"""End-to-end tests against real PDDLGym domains.

Skipped unless pddlgym and planiverse are installed (see README installation).
Run just these with:  pytest -m integration
"""

import os
import re
import subprocess
import sys
import textwrap
import warnings

import pytest

pddlgym = pytest.importorskip("pddlgym", reason="needs pddlgym")
pytest.importorskip("planiverse", reason="needs planiverse")

from planiverse.simulator.wrappers.pddlgymenv import PDDLGymEnv  # noqa: E402

from behaviour_planning_ltl.bss.behaviour_diversity_count import BehaviourDiversityCount  # noqa: E402
from behaviour_planning_ltl.bss.features.cost_bound import CostBoundTreeSearch  # noqa: E402
from behaviour_planning_ltl.bss.features.goal_predicate_ordering import (  # noqa: E402
    GoalPredicatesOrderingTreeSearch,
)
from behaviour_planning_ltl.bss.features.resources import ResourcesTreeSearch  # noqa: E402
from behaviour_planning_ltl.fbi.planner import ForbiddenBehaviorLTLPlanner  # noqa: E402

pytestmark = pytest.mark.integration

warnings.filterwarnings("ignore")  # pddlgym pulls in the retired `gym` package


def build_env(env_name, problem_index=0):
    gym_env = pddlgym.make(env_name)
    gym_env.fix_problem_index(problem_index)
    gym_env.env.seed(0)
    gym_env.reset()
    return PDDLGymEnv(env_name, gym_env)


def default_dimensions(env):
    return [GoalPredicatesOrderingTreeSearch({"env": env}), CostBoundTreeSearch({"env": env})]


def test_baking_yields_two_distinct_behaviours():
    """The README/quickstart example: bake directly, or clean the pan first."""
    env = build_env("PDDLEnvBaking-v0")
    dimensions = default_dimensions(env)

    plans = ForbiddenBehaviorLTLPlanner(env, dimensions).plan(3)

    assert len(plans) == 2, "only two behaviours exist, even though k=3"
    assert len({plan.behaviour for plan in plans}) == 2
    assert sorted(len(plan.actions) for plan in plans) == [5, 6]
    assert BehaviourDiversityCount(env, plans, dimensions).count() == 2


def test_baking_behaviours_report_their_cost():
    env = build_env("PDDLEnvBaking-v0")

    plans = ForbiddenBehaviorLTLPlanner(env, default_dimensions(env)).plan(3)
    behaviours = {plan.behaviour for plan in plans}

    assert "true & FG(cost_is_5 & plan_found_cdts)" in behaviours
    assert "true & FG(cost_is_6 & plan_found_cdts)" in behaviours


def test_single_goal_domain_emits_true_for_goal_ordering():
    """Baking has one goal predicate, so there is no ordering to distinguish."""
    env = build_env("PDDLEnvBaking-v0")

    plans = ForbiddenBehaviorLTLPlanner(env, default_dimensions(env)).plan(1)

    assert next(iter(plans)).behaviour.startswith("true & ")


def test_blocks_behaviour_records_goal_ordering():
    """With several goal predicates the ordering dimension emits (!b U a) terms."""
    env = build_env("PDDLEnvBlocks-v0")

    plans = ForbiddenBehaviorLTLPlanner(env, default_dimensions(env)).plan(1)
    behaviour = next(iter(plans)).behaviour

    assert " U " in behaviour
    assert "seen_on_b_block_a_block" in behaviour


def atoms_of(behaviour, marker):
    """{atom: polarity} for the FG(...) group holding `marker`.

    Parsed rather than substring-matched because the atom order within a group is not
    stable across processes (see test_resource_behaviour_is_reproducible_across_processes).
    """
    group = next(g for g in re.findall(r"FG\(([^)]*)\)", behaviour) if marker in g)
    return {
        atom.strip().lstrip("!"): not atom.strip().startswith("!") for atom in group.split("&")
    }


def test_resources_dimension_separates_plans_by_the_trucks_they_use():
    env = build_env("PDDLEnvDepot-v0")
    init_state, _ = env.reset()
    trucks = [o for o in init_state.objects if str(o) in ("truck0:truck", "truck1:truck")]
    assert len(trucks) == 2, "fixture assumption: Depot problem 0 has both trucks"

    dimensions = [
        ResourcesTreeSearch({"env": env, "resourceslist": trucks}),
        CostBoundTreeSearch({"env": env}),
    ]
    plans = ForbiddenBehaviorLTLPlanner(env, dimensions).plan(2)

    behaviours = {plan.behaviour for plan in plans}
    assert len(behaviours) == 2

    usage = [atoms_of(behaviour, "used_") for behaviour in behaviours]
    # One plan leaves truck0 unused; the other uses both.
    assert {"used_truck0_truck": False, "used_truck1_truck": True, "plan_found_rts": True} in usage
    assert {"used_truck0_truck": True, "used_truck1_truck": True, "plan_found_rts": True} in usage


def test_naive_mode_labels_every_plan_false():
    env = build_env("PDDLEnvBaking-v0")

    plans = ForbiddenBehaviorLTLPlanner(env, []).plan(2)

    assert {plan.behaviour for plan in plans} == {"false"}


def test_resource_behaviour_is_reproducible_across_processes():
    """Regression: the atom names used to live in a set, so their order inside the emitted
    LTLf string changed with the hash seed and behaviours differed between runs."""
    script = textwrap.dedent(
        """
        import warnings; warnings.filterwarnings("ignore")
        import pddlgym
        from planiverse.simulator.wrappers.pddlgymenv import PDDLGymEnv
        from behaviour_planning_ltl.bss.features.resources import ResourcesTreeSearch
        from behaviour_planning_ltl.bss.behaviour_space import BehaviorSpaceLTL
        from behaviour_planning_ltl.bss.tree_search_planners.sequential_plan import TreeSearchSequentialPlan

        gym_env = pddlgym.make("PDDLEnvDepot-v0")
        gym_env.fix_problem_index(0); gym_env.env.seed(0); gym_env.reset()
        env = PDDLGymEnv("PDDLEnvDepot-v0", gym_env)
        init, _ = env.reset()
        trucks = [o for o in init.objects if str(o) in ("truck0:truck", "truck1:truck")]
        dim = ResourcesTreeSearch({"env": env, "resourceslist": trucks})
        print("|".join(sorted(dim.resourcesliststr)), end="")
        print("::", end="")
        print(" & ".join(f"{r}" for r in dim.resourcesliststr), end="")
        """
    )
    outputs = set()
    for seed in ("0", "1"):
        result = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            env={**os.environ, "PYTHONHASHSEED": seed},
            check=True,
        )
        outputs.add(result.stdout.strip())

    assert len(outputs) == 1, f"atom order changed with the hash seed: {outputs}"


@pytest.mark.xfail(
    strict=True,
    reason="Gripper needs the robot to re-enter a visited room, which adds no new literal "
    "and is pruned by the default IW novelty rule, so the search returns nothing. The "
    "default is left as-is deliberately: changing the rule would move the published "
    "results. The corrected rule lives behind SearchConfig(novelty_rule='standard') "
    "and BFWS behind SearchConfig(search='bfws') — see the tests below.",
)
def test_gripper_is_solvable():
    env = build_env("PDDLEnvGripper-v0")

    plans = ForbiddenBehaviorLTLPlanner(env, [CostBoundTreeSearch({"env": env})]).plan(1)

    assert len(plans) == 1


def test_gripper_exceeds_any_practical_width_even_under_the_corrected_rule():
    """The corrected rule fixes the *revisit* obstacle (monotone widening, pinned
    in test_known_issues.py), but this instance's goal is a four-ball conjunction
    — AND[at(ball1..4, roomb)] — whose width exceeds the practical cap. Plain IW
    honestly returns nothing here at width <= 2; that is the textbook motivation
    for BFWS, which treats novelty as an ordering and does solve it (below)."""
    from behaviour_planning_ltl.bss.search_config import SearchConfig

    env = build_env("PDDLEnvGripper-v0")
    planner = ForbiddenBehaviorLTLPlanner(env, [CostBoundTreeSearch({"env": env})],
                                          config=SearchConfig(novelty_rule="standard"))

    assert planner.plan(1) == set()


def test_gripper_returns_plans_under_bfws():
    """The acceptance case: gripper solved under the corrected novelty test —
    carried by BFWS as its sort key, where an exhausted novelty budget demotes a
    state instead of discarding it."""
    from behaviour_planning_ltl.bss.search_config import SearchConfig

    env = build_env("PDDLEnvGripper-v0")
    planner = ForbiddenBehaviorLTLPlanner(env, [CostBoundTreeSearch({"env": env})],
                                          config=SearchConfig(search="bfws"))

    plans = planner.plan(1)

    assert len(plans) == 1
    plan = next(iter(plans))
    final_state = env.simulate(plan.actions)[-1]
    assert env.is_goal(final_state), "the returned plan must actually reach the goal"


def test_baking_dfa_monitor_reproduces_the_default_behaviours():
    """Equivalence on a real domain: the compiled-monitor path must return the
    same behaviour set as formula re-evaluation."""
    from behaviour_planning_ltl.bss.search_config import SearchConfig

    default_env = build_env("PDDLEnvBaking-v0")
    default_plans = ForbiddenBehaviorLTLPlanner(default_env, default_dimensions(default_env)).plan(3)

    dfa_env = build_env("PDDLEnvBaking-v0")
    dfa_planner = ForbiddenBehaviorLTLPlanner(dfa_env, default_dimensions(dfa_env),
                                              config=SearchConfig(behaviour_monitor="dfa"))
    dfa_plans = dfa_planner.plan(3)

    assert {p.behaviour for p in dfa_plans} == {p.behaviour for p in default_plans}
    metrics = dfa_planner.metrics()
    assert metrics["behaviours_found"] == 2
    assert metrics["simulator_calls_per_behaviour"] > 0
