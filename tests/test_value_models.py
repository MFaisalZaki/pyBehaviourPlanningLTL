"""Dimension value models: reachable_values() over-approximations, the R(n) subseteq F
prune, h_B, and the trie/up-set/interval structures behind them."""

from math import inf

import pytest

from behaviour_planning_ltl.bss.behaviour_values import (
    TOP,
    BehaviourCellArchive,
    IntervalValues,
    OrderingValues,
    OrderTrie,
    UpsetValues,
)
from behaviour_planning_ltl.bss.features.base import DimensionConstructorTreeSearch
from behaviour_planning_ltl.bss.features.cost_bound import CostBoundTreeSearch
from behaviour_planning_ltl.bss.features.resources import ResourcesTreeSearch
from behaviour_planning_ltl.bss.search_config import SearchConfig
from behaviour_planning_ltl.fbi.planner import ForbiddenBehaviorLTLPlanner

from conftest import ForkJoinEnv, GraphEnv, RouteTreeSearch, ThreeRouteEnv, Tool


class TestDefaultTop:
    def test_base_class_reachable_values_is_top(self, env):
        dim = RouteTreeSearch({"env": env})  # no reachable_values override
        assert dim.reachable_values(dim.init_summary()) is TOP
        assert not TOP.all_forbidden()
        assert TOP.coverage() == 0.0
        assert TOP.distance_to_new() == 0
        assert TOP.enumerate() is None

    def test_top_dimension_leaves_pruning_decisions_unchanged(self):
        """Acceptance: reachable_prune with a TOP dimension returns exactly what the
        default returns — the archive's product check cannot fire through TOP."""

        def dims(env):
            return [RouteTreeSearch({"env": env})]

        def run(config):
            env = GraphEnv()
            plans = ForbiddenBehaviorLTLPlanner(env, dims(env), config=config).plan(2)
            return {(tuple(map(str, p.actions)), p.behaviour) for p in plans}

        flagged = SearchConfig(monitor="progression", reachable_prune=True)
        assert run(flagged) == run(None)


class TestIntervalValues:
    def test_unbounded_interval_never_saturates(self):
        rv = IntervalValues(2, None, {2, 3, 4, 5, 6})
        assert not rv.all_forbidden()
        assert rv.enumerate() is None
        assert rv.distance_to_new() == 5  # first free cost is 7

    def test_bounded_interval_saturates(self):
        assert IntervalValues(2, 3, {2, 3}).all_forbidden()
        assert not IntervalValues(2, 3, {2}).all_forbidden()

    def test_prefix_beyond_horizon_is_vacuously_saturated(self):
        assert IntervalValues(4, 3, set()).all_forbidden()
        assert IntervalValues(4, 3, set()).coverage() == 1.0

    def test_distance_hits_inf_at_the_horizon(self):
        assert IntervalValues(2, 3, {2, 3}).distance_to_new() == inf

    def test_coverage_against_horizon(self):
        assert IntervalValues(2, 5, {2, 4}).coverage() == pytest.approx(0.5)

    def test_coverage_without_horizon_uses_forbidden_frontier(self):
        # cmax = max(F)+1 keeps the fraction strictly below 1: cost prunes late by nature.
        rv = IntervalValues(2, None, {2, 3})
        assert rv.coverage() == pytest.approx(2 / 3)
        assert rv.coverage() < 1.0


class TestUpsetValues:
    def test_saturation_needs_every_superset(self):
        universe = frozenset({"a", "b"})
        used = frozenset({"a"})
        assert not UpsetValues(used, universe, {frozenset({"a"})}).all_forbidden()
        both = {frozenset({"a"}), frozenset({"a", "b"})}
        assert UpsetValues(used, universe, both).all_forbidden()

    def test_coverage_is_forbidden_share_of_upward_closure(self):
        universe = frozenset({"a", "b", "c"})
        rv = UpsetValues(frozenset({"a"}), universe, {frozenset({"a"}), frozenset({"a", "b"})})
        assert rv.coverage() == pytest.approx(2 / 4)

    def test_distance_counts_resources_still_to_pick_up(self):
        universe = frozenset({"a", "b"})
        rv = UpsetValues(frozenset(), universe, {frozenset(), frozenset({"a"}), frozenset({"b"})})
        assert rv.distance_to_new() == 2  # only {a, b} is new
        rv_saturated = UpsetValues(frozenset(), universe, {frozenset(), frozenset({"a"}), frozenset({"b"}), frozenset({"a", "b"})})
        assert rv_saturated.distance_to_new() == inf

    def test_enumerate_lists_supersets(self):
        rv = UpsetValues(frozenset({"a"}), frozenset({"a", "b"}), set())
        assert sorted(rv.enumerate(), key=sorted) == [frozenset({"a"}), frozenset({"a", "b"})]


class TestOrderingValues:
    def test_trie_counts_complete_orders_below_a_prefix(self):
        trie = OrderTrie()
        trie.add(("a", "b", "c"))
        trie.add(("a", "c", "b"))
        trie.add(("a", "b", "c"))  # duplicates do not double-count
        assert trie.count_below(()) == 2
        assert trie.count_below(("a",)) == 2
        assert trie.count_below(("a", "b")) == 1
        assert trie.count_below(("b",)) == 0

    def test_subtree_full_fires_before_the_goal(self):
        """Both orders of the remaining two predicates forbidden => the node at depth 1
        is already dead — the biggest win of the trie."""
        rv = OrderingValues(("a",), ["b", "c"], forbidden_below=2)
        assert rv.all_forbidden()
        assert rv.distance_to_new() == inf
        half = OrderingValues(("a",), ["b", "c"], forbidden_below=1)
        assert not half.all_forbidden()
        assert half.coverage() == pytest.approx(0.5)
        assert half.distance_to_new() == 0

    def test_enumerate_extends_the_committed_prefix(self):
        rv = OrderingValues(("a",), ["b", "c"], 0)
        assert set(rv.enumerate()) == {("a", "b", "c"), ("a", "c", "b")}


class TestArchiveProductCheck:
    def make_cost_dim(self, horizon):
        env = GraphEnv()
        dim = CostBoundTreeSearch({"env": env})
        dim.horizon = horizon
        return dim

    def test_marginal_saturation_is_not_enough_with_two_dimensions(self):
        """R_i subseteq F_i per dimension must NOT fire the prune when the tuple product
        still contains an unfilled cell — the check is at tuple level."""
        env = ForkJoinEnv()
        cost = CostBoundTreeSearch({"env": env})
        cost.horizon = 2
        res = ResourcesTreeSearch({"env": env, "resourceslist": ForkJoinEnv.RESOURCES})
        archive = BehaviourCellArchive([cost, res])
        # Both marginals are saturated at the current point ({2} and {a}), but the
        # combination (2, {a}) is the only forbidden tuple; (2, {a,b}) etc. are free.
        archive.forbid((2, frozenset({"used_tool_a"})))
        summaries = (2, frozenset({"used_tool_a"}))
        assert not archive.all_forbidden(summaries)

    def test_product_saturation_fires(self):
        env = ForkJoinEnv()
        cost = CostBoundTreeSearch({"env": env})
        cost.horizon = 2
        res = ResourcesTreeSearch({"env": env, "resourceslist": ForkJoinEnv.RESOURCES})
        archive = BehaviourCellArchive([cost, res])
        archive.forbid((2, frozenset({"used_tool_a"})))
        archive.forbid((2, frozenset({"used_tool_a", "used_tool_b"})))
        summaries = (2, frozenset({"used_tool_a"}))
        assert archive.all_forbidden(summaries)

    def test_top_dimension_disables_the_product(self):
        env = GraphEnv()
        cost = CostBoundTreeSearch({"env": env})
        cost.horizon = 2
        route = RouteTreeSearch({"env": env})  # TOP: enumerate() is None
        archive = BehaviourCellArchive([cost, route])
        archive.forbid((2, frozenset({"b1"})))
        assert not archive.all_forbidden((2, frozenset({"b1"})))

    def test_empty_forbidden_set_never_prunes(self):
        archive = BehaviourCellArchive([self.make_cost_dim(horizon=1)])
        assert not archive.all_forbidden((5,))  # even though lo > horizon


class TestArchiveHeuristics:
    def test_attract_is_zero_while_an_unfilled_cell_is_adjacent(self):
        env = GraphEnv()
        cost = CostBoundTreeSearch({"env": env})
        archive = BehaviourCellArchive([cost])
        archive.forbid((2,))
        assert archive.attract_distance((2,)) == 1  # cost 3 is free
        assert archive.attract_distance((3,)) == 0

    def test_coverage_exact_over_enumerable_product(self):
        env = GraphEnv()
        cost = CostBoundTreeSearch({"env": env})
        cost.horizon = 3
        archive = BehaviourCellArchive([cost])
        archive.forbid((2,))
        assert archive.coverage((2,)) == pytest.approx(0.5)  # {2,3}, one forbidden

    def test_heuristic_names(self):
        env = GraphEnv()
        archive = BehaviourCellArchive([CostBoundTreeSearch({"env": env})])
        assert archive.heuristic("none", (0,)) == 0
        assert archive.heuristic("coverage", (0,)) >= 0
        assert archive.heuristic("attract", (0,)) >= 0


class TestHorizonPruning:
    """End-to-end: the horizon gives the cost dimension a finite tail, so the hard prune
    can actually retire the cost-3 route once cost 2 is forbidden."""

    def dims(self, env):
        return [CostBoundTreeSearch({"env": env})]

    def test_without_horizon_both_costs_are_found(self):
        env = ThreeRouteEnv()
        config = SearchConfig(monitor="progression", reachable_prune=True)
        plans = ForbiddenBehaviorLTLPlanner(env, self.dims(env), config=config).plan(2)
        assert sorted(len(p.actions) for p in plans) == [2, 3]

    def test_horizon_cuts_the_costlier_route(self):
        env = ThreeRouteEnv()
        config = SearchConfig(monitor="progression", reachable_prune=True, horizon=2)
        planner = ForbiddenBehaviorLTLPlanner(env, self.dims(env), config=config)
        plans = planner.plan(2)
        behaviours = {p.behaviour for p in plans}
        assert behaviours == {"FG(cost_is_2 & plan_found_cdts)"}
        assert planner.behaviour_space.metrics.nodes_pruned_value > 0


class TestSummariesMatchPlanValues:
    """The archive's in-search dedup uses summaries at goal nodes; check() forbids
    plan_value tuples. The two must agree or archive mode double-counts."""

    def test_cost_and_resources_summaries_converge_to_plan_values(self):
        env = ForkJoinEnv()
        cost = CostBoundTreeSearch({"env": env})
        res = ResourcesTreeSearch({"env": env, "resourceslist": ForkJoinEnv.RESOURCES})
        actions = [Tool("tool_a", "ready"), *[a for a, s in env.successors(env.simulate([Tool("tool_a", "ready")])[-1])]]
        trace = env.simulate(actions)

        for dim in (cost, res):
            summary = dim.init_summary()
            for t, state in enumerate(trace[1:], start=1):
                summary = dim.update_summary(summary, t, actions[:t], state)
            ltl_trace = [dim.extract_ltl(t, actions[:t], state) for t, state in enumerate(trace[1:], start=1)]
            assert summary == dim.plan_value(actions, ltl_trace)


def test_base_dimension_defaults_are_noops(env):
    class Bare(DimensionConstructorTreeSearch):
        def __init__(self, info):
            super().__init__("BareDim", info)

    dim = Bare({"env": env})
    assert dim.init_summary() is None
    assert dim.update_summary(None, 1, [], None) is None
    assert dim.plan_value([], []) is None
    assert dim.partition_key(None) is None
    dim.forbid_value("anything")  # must not raise
