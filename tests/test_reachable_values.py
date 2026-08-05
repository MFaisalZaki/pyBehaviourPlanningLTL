"""reachable_values(): the monotonicity facts the DFA lacks, and the h_B built on them.

Each dimension over-approximates the behaviour values any completion of a prefix can
still produce: cost is the interval [cost(n), horizon], resources the upward closure of
the used-set, orderings the extensions of the committed permutation prefix. The hard
prune R(n) ⊆ F and both h_B variants are one construction over that machinery.
"""

import math

import pytest

from behaviour_planning_ltl.bss.features.base import DimensionConstructorTreeSearch
from behaviour_planning_ltl.bss.features.cost_bound import CostBoundTreeSearch
from behaviour_planning_ltl.bss.features.goal_predicate_ordering import (
    GoalPredicatesOrderingTreeSearch,
    OrderingValues,
)
from behaviour_planning_ltl.bss.features.reachable import TOP, FiniteValues
from behaviour_planning_ltl.bss.features.resources import ResourcesTreeSearch, ResourceValues
from behaviour_planning_ltl.bss.heuristics import AttractHeuristic, OverlapHeuristic
from behaviour_planning_ltl.bss.search_configuration import SearchConfiguration
from behaviour_planning_ltl.bss.search_context import SearchContext
from behaviour_planning_ltl.bss.search_statistics import SearchStatistics
from behaviour_planning_ltl.fbi.planner import ForbiddenBehaviorLTLPlanner

from conftest import GraphEnv, RouteTreeSearch


# --- stubs built on the real dimension classes ------------------------------------------
# The parsing/formatting methods under test are the real ones; only the environment-
# dependent constructors are bypassed.


def cost_dimension(env=None):
    return CostBoundTreeSearch({"env": env or GraphEnv()})


def resources_dimension(resources=("used_truck0", "used_truck1")):
    dim = ResourcesTreeSearch.__new__(ResourcesTreeSearch)
    dim.resourcesliststr = sorted(resources)
    dim.plan_found_str = "plan_found_rts"
    return dim


def ordering_dimension(goals=("seen_a", "seen_b", "seen_c")):
    dim = GoalPredicatesOrderingTreeSearch.__new__(GoalPredicatesOrderingTreeSearch)
    dim.goal_predicates = [(None, g) for g in goals]
    return dim


# --- cost: the interval [cost(n), horizon] ----------------------------------------------


def test_cost_reachable_values_are_the_tail_interval():
    dim = cost_dimension()
    values = dim.reachable_values(2, horizon=5)

    assert [dim.value_cost(v) for v in values.iter_values()] == [2, 3, 4, 5]
    assert values.size() == 4
    assert values.contains(dim.value_string(2)) and values.contains(dim.value_string(5))
    assert not values.contains(dim.value_string(1)), "cost never decreases"
    assert not values.contains(dim.value_string(6)), "the horizon caps the tail"
    assert values.distance(dim.value_string(4)) == 2.0
    assert values.distance(dim.value_string(1)) == math.inf


def test_cost_prefix_state_counts_steps(env):
    dim = cost_dimension(env)
    state = dim.prefix_state_initial()
    for _ in range(3):
        state = dim.prefix_state_advance(state, {"anything": True})
    assert state == 3
    assert dim.cell_of(state) is None, "cost deliberately contributes no partition cell"


def test_cost_prunes_late_by_its_nature():
    """With the default 1000-step horizon the tail interval dwarfs any forbidden set, so
    R(n) ⊆ F cannot fire on a cost dimension — documented behaviour, not a defect."""
    dim = cost_dimension()
    context = SearchContext(
        SearchConfiguration(prune_early=True),
        SearchStatistics(),
        dimensions=[dim],
        forbidden_values=[(dim.value_string(c),) for c in range(2, 12)],
        horizon=1000,
    )
    assert not context.reachable_values_prune((2,))


def test_cost_saturates_only_when_the_whole_tail_is_forbidden():
    dim = cost_dimension()
    context = SearchContext(
        SearchConfiguration(prune_early=True),
        SearchStatistics(),
        dimensions=[dim],
        forbidden_values=[(dim.value_string(c),) for c in (3, 4, 5)],
        horizon=5,
    )
    assert context.reachable_values_prune((3,)), "[3,5] fully forbidden"
    assert not context.reachable_values_prune((2,)), "cost 2 still reachable"


# --- resources: the upward closure of the used-set ---------------------------------------


def test_resource_value_string_round_trips():
    dim = resources_dimension()
    value = dim.value_string({"used_truck1"})
    assert value == "FG(!used_truck0 & used_truck1 & plan_found_rts)"
    assert dim.value_used_set(value) == frozenset({"used_truck1"})
    assert dim.value_used_set("FG(garbage & atoms)") is None


def test_resource_reachable_values_are_supersets_of_the_used_set():
    dim = resources_dimension()
    values = dim.reachable_values(frozenset({"used_truck1"}))

    assert values.contains(dim.value_string({"used_truck1"}))
    assert values.contains(dim.value_string({"used_truck0", "used_truck1"}))
    assert not values.contains(dim.value_string(set())), "the used-set is inflationary"
    assert values.size() == 2
    assert sorted(values.iter_values()) == sorted(
        [dim.value_string({"used_truck1"}), dim.value_string({"used_truck0", "used_truck1"})]
    )
    assert values.distance(dim.value_string({"used_truck0", "used_truck1"})) == 1.0


def test_resource_prefix_state_accumulates_used_atoms():
    dim = resources_dimension()
    state = dim.prefix_state_initial()
    state = dim.prefix_state_advance(state, {"used_truck1": True, "used_truck0": False})
    state = dim.prefix_state_advance(state, {"used_truck1": True})
    assert state == frozenset({"used_truck1"})
    assert dim.cell_of(state) == state


def test_resource_upward_closure_prune():
    """Prune exactly when the whole upward closure is contained in the forbidden set."""
    dim = resources_dimension()
    both_supersets = [
        (dim.value_string({"used_truck1"}),),
        (dim.value_string({"used_truck0", "used_truck1"}),),
    ]
    context = SearchContext(
        SearchConfiguration(prune_early=True), SearchStatistics(),
        dimensions=[dim], forbidden_values=both_supersets, horizon=10,
    )
    assert context.reachable_values_prune((frozenset({"used_truck1"}),))
    assert not context.reachable_values_prune((frozenset(),)), "the empty used-set escapes"


# --- orderings: extensions of the committed prefix ---------------------------------------


def test_ordering_value_string_round_trips():
    dim = ordering_dimension()
    value = dim.value_string(("seen_a", "seen_b", "seen_c"))
    assert value == "(!seen_b U seen_a) & (!seen_c U seen_b)"
    assert dim.value_ordering(value) == ("seen_a", "seen_b", "seen_c")
    assert dim.value_ordering("true") == ()
    assert dim.value_ordering("FG(cost_is_2 & pf)") is None


def test_ordering_reachable_values_extend_the_committed_prefix():
    dim = ordering_dimension()
    values = dim.reachable_values(("seen_b",))

    assert values.size() == 2, "two goals left to order"
    assert set(values.iter_values()) == {
        dim.value_string(("seen_b", "seen_a", "seen_c")),
        dim.value_string(("seen_b", "seen_c", "seen_a")),
    }
    assert not values.contains(dim.value_string(("seen_a", "seen_b", "seen_c"))), (
        "a witnessed order never unhappens"
    )
    assert values.distance(dim.value_string(("seen_b", "seen_c", "seen_a"))) == 2.0


def test_ordering_prefix_state_appends_first_seen_goals_in_declaration_order():
    dim = ordering_dimension()
    state = dim.prefix_state_initial()
    state = dim.prefix_state_advance(state, {"seen_b": True})
    state = dim.prefix_state_advance(state, {"seen_a": True, "seen_c": True, "seen_b": True})
    assert state == ("seen_b", "seen_a", "seen_c"), "ties break by goal declaration order"


def test_ordering_trie_prune_fires_well_before_the_goal():
    """Once the committed prefix's whole subtree of orderings is forbidden, the prune
    fires — mid-search, no goal in sight. This is the biggest win of the section."""
    dim = ordering_dimension()
    forbidden = [
        (dim.value_string(("seen_a", "seen_b", "seen_c")),),
        (dim.value_string(("seen_a", "seen_c", "seen_b")),),
    ]
    context = SearchContext(
        SearchConfiguration(prune_early=True), SearchStatistics(),
        dimensions=[dim], forbidden_values=forbidden, horizon=10,
    )
    assert context.reachable_values_prune((("seen_a",),)), "both extensions of (a) known"
    assert not context.reachable_values_prune((("seen_b",),))
    assert not context.reachable_values_prune(((),)), "4 of 6 orderings still open"


# --- the default: TOP -------------------------------------------------------------------


def test_default_reachable_values_is_top_and_never_prunes(env):
    dim = RouteTreeSearch({"env": env})  # no overrides: inherits the base defaults
    assert dim.reachable_values(dim.prefix_state_initial()) is TOP
    assert TOP.size() is None and TOP.contains("anything") and TOP.distance("x") == 0.0

    context = SearchContext(
        SearchConfiguration(prune_early=True), SearchStatistics(),
        dimensions=[dim], forbidden_values=[("whatever",)], horizon=10,
    )
    assert not context.reachable_values_prune((None,)), "TOP leaves pruning decisions unchanged"


def test_prune_early_with_top_dimensions_changes_nothing_end_to_end(env, dimensions):
    """RouteTreeSearch has no reachable_values; CostBound's tail never saturates at the
    default horizon: prune_early must return exactly the published plans."""
    plain = ForbiddenBehaviorLTLPlanner(GraphEnv(), dimensions).plan(5)

    env2 = GraphEnv()
    dims2 = [RouteTreeSearch({"env": env2}), CostBoundTreeSearch({"env": env2})]
    config = SearchConfiguration(monitor="dfa", prune_early=True)
    early = ForbiddenBehaviorLTLPlanner(env2, dims2, config=config).plan(5)

    assert {p.behaviour for p in plain} == {p.behaviour for p in early}


# --- the joint check is exact, not per-dimension -----------------------------------------


def test_joint_prune_needs_every_combination_forbidden():
    """F = {(1,a),(2,b)} with R = {1,2} x {a,b}: projections are covered but the joint
    set is not — the exact product check must not prune."""
    config, stats = SearchConfiguration(prune_early=True), SearchStatistics()

    class StubDim(DimensionConstructorTreeSearch):
        def __init__(self, values):
            self.values = values  # skip the base constructor: no env needed

        def reachable_values(self, prefix_state, horizon=None):
            return FiniteValues(self.values)

    d1, d2 = StubDim(["1", "2"]), StubDim(["a", "b"])
    partial = SearchContext(config, stats, dimensions=[d1, d2],
                            forbidden_values=[("1", "a"), ("2", "b")], horizon=10)
    assert not partial.reachable_values_prune((None, None))

    full = SearchContext(config, stats, dimensions=[d1, d2],
                         forbidden_values=[("1", "a"), ("1", "b"), ("2", "a"), ("2", "b")],
                         horizon=10)
    assert full.reachable_values_prune((None, None))


# --- h_B --------------------------------------------------------------------------------


def test_overlap_heuristic_gives_cost_a_signal_from_the_root():
    dim = cost_dimension()
    forbidden = [(dim.value_string(c),) for c in (0, 1, 2, 3)]
    h = OverlapHeuristic([dim], forbidden, horizon=7)

    assert h.value((0,)) == pytest.approx(4 / 8)
    assert h.value((2,)) == pytest.approx(2 / 6), "passed costs drop out of both sides"
    assert h.value((4,)) == 0.0, "everything forbidden is now unreachable"


def test_overlap_of_one_is_exactly_the_hard_prune():
    dim = cost_dimension()
    forbidden = [(dim.value_string(c),) for c in (3, 4, 5)]
    h = OverlapHeuristic([dim], forbidden, horizon=5)
    context = SearchContext(
        SearchConfiguration(prune_early=True), SearchStatistics(),
        dimensions=[dim], forbidden_values=forbidden, horizon=5,
    )
    assert h.value((3,)) == 1.0
    assert context.reachable_values_prune((3,)), "h_B = 1 recovers the hard prune"
    assert h.value((2,)) < 1.0
    assert not context.reachable_values_prune((2,))


def test_attract_heuristic_names_the_nearest_unfilled_cell():
    dim = cost_dimension()
    h = AttractHeuristic([dim], [(dim.value_string(2),), (dim.value_string(3),)], horizon=10)

    assert h.value((4,)) == 0.0, "cost 4 is free and unfilled"
    assert h.value((2,)) == 2.0, "2 and 3 are filled: walk to 4"
    assert h.value((1,)) == 0.0, "cost 1 itself is unfilled"


def test_attract_heuristic_is_infinite_exactly_when_the_hard_prune_fires():
    dim = cost_dimension()
    forbidden = [(dim.value_string(c),) for c in (3, 4, 5)]
    h = AttractHeuristic([dim], forbidden, horizon=5)
    context = SearchContext(
        SearchConfiguration(prune_early=True), SearchStatistics(),
        dimensions=[dim], forbidden_values=forbidden, horizon=5,
    )
    assert h.value((3,)) == math.inf
    assert context.reachable_values_prune((3,))
    assert h.value((2,)) == 0.0


def test_attract_heuristic_composes_dimensions():
    cost = cost_dimension()
    order = ordering_dimension(("seen_a", "seen_b"))
    filled = [
        (cost.value_string(2), order.value_string(("seen_a", "seen_b"))),
    ]
    h = AttractHeuristic([cost, order], filled, horizon=10)

    # At cost 2 with 'a' committed: the filled cell is the nearest at base distance
    # (1 unseen goal), but (cost 3, a-then-b) escapes at +1.
    assert h.value((2, ("seen_a",))) == 2.0
    # With 'b' committed first nothing nearby is filled: base distance only.
    assert h.value((2, ("seen_b",))) == 1.0


def test_attract_heuristic_is_flat_before_anything_is_forbidden():
    dim = cost_dimension()
    h = AttractHeuristic([dim], [], horizon=10)
    assert h.value((0,)) == 0.0
    assert h.value((5,)) == 0.0
