"""The forbid-behaviour loop: does it actually return behaviourally distinct plans?"""

import pytest

from behaviour_planning_ltl.bss.behaviour_diversity_count import BehaviourDiversityCount
from behaviour_planning_ltl.bss.features.cost_bound import CostBoundTreeSearch
from behaviour_planning_ltl.fbi.planner import ForbiddenBehaviorLTLPlanner

from conftest import (
    GoalIsTerminalEnv,
    GraphEnv,
    RouteTreeSearch,
    ThreeRouteEnv,
    UnsolvableEnv,
    bfs_reaches_goal,
    route_of,
)


def test_finds_both_routes_as_distinct_behaviours(env, dimensions):
    plans = ForbiddenBehaviorLTLPlanner(env, dimensions).plan(2)

    assert len(plans) == 2
    assert len({plan.behaviour for plan in plans}) == 2, "the two routes must not collapse"
    assert sorted(route_of(p) for p in plans) == [
        ("move(a1)", "move(a2)", "move(depot)"),
        ("move(b1)", "move(depot)"),
    ]


def test_behaviour_distinguishes_routes_not_just_cost(env, dimensions):
    """The route dimension must contribute; behaviours differ in visited_* atoms."""
    plans = ForbiddenBehaviorLTLPlanner(env, dimensions).plan(2)
    by_route = {route_of(plan): plan.behaviour for plan in plans}

    short = by_route[("move(b1)", "move(depot)")]
    long = by_route[("move(a1)", "move(a2)", "move(depot)")]

    assert "visited_b1 & plan_found_rts" in short
    assert "!visited_a1" in short
    assert "visited_a1 & visited_a2" in long
    assert "!visited_b1" in long


def test_plan_returns_at_most_k(env, dimensions):
    plans = ForbiddenBehaviorLTLPlanner(env, dimensions).plan(1)

    assert len(plans) == 1


def test_returns_fewer_than_k_when_behaviours_are_exhausted(env, dimensions):
    """Fewer than k is a normal answer: this problem only has two behaviours."""
    plans = ForbiddenBehaviorLTLPlanner(env, dimensions).plan(5)

    assert len(plans) == 2


def test_naive_mode_makes_no_behavioural_distinctions(env):
    """features=[] is the top-k baseline: every plan gets the behaviour 'false'."""
    plans = ForbiddenBehaviorLTLPlanner(env, []).plan(2)

    assert len(plans) == 2
    assert {plan.behaviour for plan in plans} == {"false"}


def test_planner_is_deterministic():
    """Two independent runs over a fresh env produce the same behaviours."""

    def run():
        env = GraphEnv()
        dimensions = [RouteTreeSearch({"env": env}), CostBoundTreeSearch({"env": env})]
        return {plan.behaviour for plan in ForbiddenBehaviorLTLPlanner(env, dimensions).plan(2)}

    assert run() == run()


def test_forbidding_behaviours_finds_more_diversity_than_top_k():
    """The paper's central claim, on a problem that can tell the two apart.

    Two routes cost 2 and one costs 3. Top-k takes both cheap routes and gets one
    behaviour; forbidding cost_is_2 forces the planner onto the cost_is_3 route.
    """
    fbi_env = ThreeRouteEnv()
    fbi_dimensions = [CostBoundTreeSearch({"env": fbi_env})]
    fbi_plans = ForbiddenBehaviorLTLPlanner(fbi_env, fbi_dimensions).plan(2)

    topk_env = ThreeRouteEnv()
    topk_plans = ForbiddenBehaviorLTLPlanner(topk_env, []).plan(2)
    topk_scored = BehaviourDiversityCount(topk_env, topk_plans, [CostBoundTreeSearch({"env": topk_env})])

    assert len(fbi_plans) == 2 and len(topk_plans) == 2, "same k for a fair comparison"
    assert BehaviourDiversityCount(fbi_env, fbi_plans, fbi_dimensions).count() == 2
    assert topk_scored.count() == 1, "top-k returns two plans of the same cost"


def test_forbidding_a_behaviour_forces_a_different_cost():
    env = ThreeRouteEnv()
    dimensions = [CostBoundTreeSearch({"env": env})]

    plans = ForbiddenBehaviorLTLPlanner(env, dimensions).plan(2)

    assert sorted(len(plan.actions) for plan in plans) == [2, 3]


def test_diversity_count_matches_number_of_distinct_behaviours(env, dimensions):
    plans = ForbiddenBehaviorLTLPlanner(env, dimensions).plan(2)

    assert BehaviourDiversityCount(env, plans, dimensions).count() == 2


def test_diversity_count_collapses_duplicate_behaviours(env, dimensions):
    """count() is over distinct behaviours, not plans, so duplicates do not inflate it."""
    plans = list(ForbiddenBehaviorLTLPlanner(env, dimensions).plan(2))

    counter = BehaviourDiversityCount(env, plans + plans, dimensions)

    assert len(counter.planslist) == 4
    assert counter.count() == 2


def test_diversity_count_annotates_plans_with_their_behaviour(env, dimensions):
    plans = list(ForbiddenBehaviorLTLPlanner(env, dimensions).plan(2))
    counter = BehaviourDiversityCount(env, plans, dimensions)
    counter.count()

    assert all(getattr(plan, "behaviour", None) for plan in counter.planslist)


def test_unsolvable_problem_returns_no_plans():
    """Regression: an empty plan set used to reach the LTLf parser as an empty string and
    raise, instead of reporting that there is nothing to find."""
    env = UnsolvableEnv()
    assert bfs_reaches_goal(env) is None, "fixture assumption: the goal is unreachable"

    assert ForbiddenBehaviorLTLPlanner(env, [CostBoundTreeSearch({"env": env})]).plan(1) == set()


def test_goal_state_marked_terminal_yields_no_plans():
    """Terminal successors are dropped before the goal test, so a goal marked terminal is
    invisible to the search (the trap in docs/03). It now reports no plans rather than
    crashing, but it still finds nothing — do not mark goal states terminal.
    """
    env = GoalIsTerminalEnv()
    assert bfs_reaches_goal(env), "the goal is reachable; only is_terminal hides it"

    assert ForbiddenBehaviorLTLPlanner(env, [CostBoundTreeSearch({"env": env})]).plan(1) == set()


def test_solver_timeout_is_enforced(env, dimensions):
    planner = ForbiddenBehaviorLTLPlanner(env, dimensions)
    planner.solver_timeout = 0

    with pytest.raises(TimeoutError):
        planner.plan(2)


def test_solver_timeout_can_be_disabled(env, dimensions):
    planner = ForbiddenBehaviorLTLPlanner(env, dimensions)
    planner.solver_timeout = None

    assert len(planner.plan(2)) == 2


def test_generous_timeout_does_not_interfere(env, dimensions):
    planner = ForbiddenBehaviorLTLPlanner(env, dimensions)
    planner.solver_timeout = 600

    assert len(planner.plan(2)) == 2
