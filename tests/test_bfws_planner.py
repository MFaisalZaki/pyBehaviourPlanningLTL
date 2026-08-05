"""BFWS: novelty as a sort key over (#g, behaviour cell) partitions, never a filter.

Nothing is discarded by width, so problems the IW rule cannot solve (state revisits)
become solvable, while on the small environments the same behaviours come back. The
ordering is < w, #g, h_B >; with no goal structure it degrades to < w_cell, h_B > —
"no goal signal available", not h_B standing in for goal progress.
"""

import pytest

from behaviour_planning_ltl.bss.behaviour_diversity_count import BehaviourDiversityCount
from behaviour_planning_ltl.bss.features.cost_bound import CostBoundTreeSearch
from behaviour_planning_ltl.bss.search_configuration import SearchConfiguration
from behaviour_planning_ltl.bss.tree_search_planners.bfws_planner import make_goal_counter
from behaviour_planning_ltl.fbi.planner import ForbiddenBehaviorLTLPlanner

from conftest import (
    GoalOrderDimension,
    GraphEnv,
    RevisitEnv,
    RouteTreeSearch,
    ThreeGoalsEnv,
    ThreeRouteEnv,
    UnsolvableEnv,
    route_of,
)


class CountingThreeGoalsEnv(ThreeGoalsEnv):
    """Opts into the #g signal the way any simulator can: one method."""

    def unachieved_goal_count(self, state):
        return len(self.GOALS) - len(state.achieved)


BFWS = SearchConfiguration(search="bfws")
BFWS_FULL = SearchConfiguration(
    search="bfws", closed_list="literals-and-monitor",
    prune_early=True, heuristic="hb-attract",
)


def behaviours_of(plans):
    return {plan.behaviour for plan in plans}


@pytest.mark.parametrize("config", [BFWS, BFWS_FULL])
def test_bfws_finds_the_same_behaviours_on_the_two_route_graph(config):
    env = GraphEnv()
    dims = [RouteTreeSearch({"env": env}), CostBoundTreeSearch({"env": env})]
    plans = ForbiddenBehaviorLTLPlanner(env, dims, config=config).plan(5)

    baseline_env = GraphEnv()
    baseline_dims = [RouteTreeSearch({"env": baseline_env}), CostBoundTreeSearch({"env": baseline_env})]
    baseline = ForbiddenBehaviorLTLPlanner(baseline_env, baseline_dims).plan(5)

    assert behaviours_of(plans) == behaviours_of(baseline)


def test_bfws_reaches_every_ordering_behaviour():
    env = CountingThreeGoalsEnv()
    dims = [GoalOrderDimension({"env": env}, goals=env.GOALS)]
    config = SearchConfiguration(search="bfws", heuristic="hb-attract", prune_early=True)
    plans = ForbiddenBehaviorLTLPlanner(env, dims, config=config).plan(6)

    assert len(behaviours_of(plans)) == 6
    assert BehaviourDiversityCount(env, plans, dims).count() == 6


def test_bfws_solves_problems_that_need_a_state_revisit():
    """The gripper shape: the only plan passes back through an already-seen state.
    Nothing is filtered in BFWS, so the plan is found; the published IW rule cannot."""
    env = RevisitEnv()
    plans = ForbiddenBehaviorLTLPlanner(env, [CostBoundTreeSearch({"env": env})], config=BFWS).plan(1)

    assert [[str(a) for a in p.actions] for p in plans] == [
        ["move(hall)", "move(key_room)", "move(hall)", "move(door)"]
    ]


def test_bfws_handles_naive_topk_and_unsolvable_cases():
    assert len(ForbiddenBehaviorLTLPlanner(GraphEnv(), [], config=BFWS).plan(2)) == 2

    env = UnsolvableEnv()
    assert ForbiddenBehaviorLTLPlanner(env, [CostBoundTreeSearch({"env": env})], config=BFWS).plan(1) == set()


def test_bfws_respects_the_solver_timeout():
    env = GraphEnv()
    dims = [RouteTreeSearch({"env": env}), CostBoundTreeSearch({"env": env})]
    planner = ForbiddenBehaviorLTLPlanner(env, dims, config=BFWS)
    planner.solver_timeout = 0

    with pytest.raises(TimeoutError):
        planner.plan(2)


def test_bfws_is_deterministic():
    def run():
        env = ThreeRouteEnv()
        dims = [CostBoundTreeSearch({"env": env})]
        config = SearchConfiguration(search="bfws", heuristic="hb-overlap")
        plans = ForbiddenBehaviorLTLPlanner(env, dims, config=config).plan(3)
        return sorted((route_of(p), p.behaviour) for p in plans)

    assert run() == run()


def test_goal_counter_resolution_tiers():
    """A simulator method wins; PDDLGym internals are the fallback; otherwise None —
    and None means the no-goal-signal ordering, by construction not a missing feature."""
    assert make_goal_counter(GraphEnv()) is None

    counting = CountingThreeGoalsEnv()
    counter = make_goal_counter(counting)
    assert counter is not None
    state, _ = counting.reset()
    assert counter(state) == 3


def test_bfws_statistics_feed_the_budget_metrics():
    env = GraphEnv()
    dims = [RouteTreeSearch({"env": env}), CostBoundTreeSearch({"env": env})]
    planner = ForbiddenBehaviorLTLPlanner(env, dims, config=BFWS)
    planner.plan(2)
    stats = planner.statistics()

    assert stats["behaviours-found"] == 2
    assert stats["simulator-calls"] > 0
    assert stats["simulator-calls-per-behaviour"] > 0
