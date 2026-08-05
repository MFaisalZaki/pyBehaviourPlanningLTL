"""The opt-in search configurations: DFA monitoring, the (literals, q)
closed list, the R(n) ⊆ F early prune, h_B, BFWS, and the corrected novelty
rule. Defaults are covered by test_planner.py — everything here opts in and
must reduce to the default behaviour whenever its machinery has nothing to
say.
"""

import math

import pytest

from behaviour_planning_ltl.bss.behaviour_space import BehaviorSpaceLTL
from behaviour_planning_ltl.bss.features.cost_bound import CostBoundTreeSearch
from behaviour_planning_ltl.bss.forbidden_space import ForbiddenBehaviourIndex
from behaviour_planning_ltl.bss.search_config import SearchConfig
from behaviour_planning_ltl.bss.tree_search_planners.iw_planner import IWPlanner
from behaviour_planning_ltl.fbi.planner import ForbiddenBehaviorLTLPlanner

from conftest import (
    DiamondEnv,
    GraphEnv,
    PathTreeSearch,
    RevisitEnv,
    RouteTreeSearch,
    ThreeRouteEnv,
    TokenEnv,
    TokenOrderingTreeSearch,
    route_of,
)


def graph_dimensions(env):
    return [RouteTreeSearch({"env": env}), CostBoundTreeSearch({"env": env})]


def solve(env_cls, dims_fn, k, config):
    env = env_cls()
    planner = ForbiddenBehaviorLTLPlanner(env, dims_fn(env), config=config)
    plans = planner.plan(k)
    return planner, {route_of(p) for p in plans}, {p.behaviour for p in plans}


# --- DFA monitoring is output-equivalent to formula evaluation ------------


@pytest.mark.parametrize("config", [
    SearchConfig(monitor='dfa'),
    SearchConfig(monitor='dfa', novelty_rule='standard'),
    SearchConfig(search='bfws', monitor='dfa'),
])
def test_dfa_monitoring_reproduces_formula_results(config):
    _, base_routes, base_behaviours = solve(GraphEnv, graph_dimensions, 2, None)
    _, routes, behaviours = solve(GraphEnv, graph_dimensions, 2, config)
    assert routes == base_routes
    assert behaviours == base_behaviours


def test_dfa_monitoring_reproduces_formula_results_on_three_routes():
    _, base_routes, _ = solve(
        ThreeRouteEnv, lambda e: [CostBoundTreeSearch({"env": e})], 2, None)
    _, routes, _ = solve(
        ThreeRouteEnv, lambda e: [CostBoundTreeSearch({"env": e})], 2, SearchConfig(monitor='dfa'))
    assert routes == base_routes


# --- the (literals, q) closed list ----------------------------------------


def test_literals_only_closed_list_drops_a_reachable_behaviour():
    """DiamondEnv's two arms converge on identical literals at mid, so the
    closed list keyed on literals alone merges them and the second behaviour
    is unreachable — the completeness leak."""
    _, _, behaviours = solve(
        DiamondEnv, lambda e: [PathTreeSearch({"env": e})], 2,
        SearchConfig(search='bfws', monitor='formula'))
    assert len(behaviours) == 1


def test_literals_q_closed_list_recovers_the_dropped_behaviour():
    """Same search, closed list keyed on (literals, monitor states): the two
    arrivals at mid differ in q, both survive, both behaviours come back."""
    _, routes, behaviours = solve(
        DiamondEnv, lambda e: [PathTreeSearch({"env": e})], 2,
        SearchConfig(search='bfws', monitor='dfa'))
    assert len(behaviours) == 2
    assert routes == {
        ("move(a)", "move(mid)", "move(end)"),
        ("move(b)", "move(mid)", "move(end)"),
    }


# --- reachable_values(): the TOP default and the early prune --------------


def test_top_default_leaves_pruning_decisions_unchanged():
    """Dimensions that keep the base-class defaults report TOP, so switching
    early_prune on must change nothing — not the plans, not even the number
    of expansions."""
    off, routes_off, _ = solve(GraphEnv, graph_dimensions, 2, SearchConfig())
    on, routes_on, _ = solve(GraphEnv, graph_dimensions, 2, SearchConfig(early_prune=True))
    assert routes_on == routes_off
    assert on.statistics()['expansions'] == off.statistics()['expansions']


def token_dimensions(env):
    return [TokenOrderingTreeSearch({"env": env})]


def test_early_prune_returns_the_same_plans():
    """R(n) ⊆ F is a prune, not a policy change: the plan set is identical,
    only the effort drops. This is also the trap-state acceptance test at
    the search level — no node with a satisfiable (unforbidden) completion
    may be removed, or a behaviour would go missing here."""
    _, routes_off, behaviours_off = solve(TokenEnv, token_dimensions, 2, SearchConfig())
    _, routes_on, behaviours_on = solve(TokenEnv, token_dimensions, 2, SearchConfig(early_prune=True))
    assert routes_on == routes_off
    assert behaviours_on == behaviours_off
    assert len(behaviours_on) == 2


def test_early_prune_fires_before_the_goal():
    """The TokenOrdering formula is guarded (prunes at the goal only), so any
    saved expansions are the value-level R(n) ⊆ F check firing earlier."""
    off, _, _ = solve(TokenEnv, token_dimensions, 2, SearchConfig())
    on, _, _ = solve(TokenEnv, token_dimensions, 2, SearchConfig(early_prune=True))
    assert on.statistics()['expansions'] < off.statistics()['expansions']


# --- h_B ------------------------------------------------------------------


class StubDimension:
    """A hand-controlled dimension for exercising the index in isolation."""

    def __init__(self, reachable, distances):
        self.reachable = reachable
        self.distances = distances

    def reachable_values(self, prefix, limit):
        if self.reachable is None or len(self.reachable) > limit:
            return None
        return list(self.reachable)

    def distance_to_value(self, prefix, value):
        return self.distances.get(value, math.inf)


def test_hard_prune_requires_every_completion_forbidden():
    dim = StubDimension(reachable=[1, 2], distances={})
    index = ForbiddenBehaviourIndex([dim], [(1,), (2,)])
    assert index.should_prune({})
    index = ForbiddenBehaviourIndex([dim], [(1,)])
    assert not index.should_prune({}), "value 2 is still reachable and unforbidden"


def test_hard_prune_is_conservative_under_top():
    dim = StubDimension(reachable=None, distances={})
    index = ForbiddenBehaviourIndex([dim], [(1,)])
    assert not index.should_prune({})


def test_coverage_heuristic_recovers_the_hard_prune_at_one():
    dim = StubDimension(reachable=[1, 2], distances={})
    index = ForbiddenBehaviourIndex([dim], [(1,), (2,)])
    assert index.h_coverage({}) == 1.0
    index = ForbiddenBehaviourIndex([dim], [(1,)])
    assert index.h_coverage({}) == 0.5


def test_attraction_heuristic_targets_the_nearest_unfilled_cell():
    # Domains {1, 2} × {'p', 'q'} with three cells forbidden: the only
    # unfilled cell is (2, 'q'), at distance 3 + 4 from this prefix.
    first = StubDimension(reachable=None, distances={1: 0, 2: 3})
    second = StubDimension(reachable=None, distances={'p': 0, 'q': 4})
    index = ForbiddenBehaviourIndex([first, second], [(1, 'p'), (1, 'q'), (2, 'p')])
    assert index.unfilled_cells() == [(2, 'q')]
    assert index.h_attract({}) == 7


def test_attraction_heuristic_is_flat_at_k1():
    """With one behaviour forbidden the known universe IS the forbidden set:
    nothing to steer towards yet."""
    dim = StubDimension(reachable=None, distances={})
    index = ForbiddenBehaviourIndex([dim], [(1,)])
    assert index.unfilled_cells() == []
    assert index.h_attract({}) == 0


def test_attraction_skips_unreachable_cells():
    first = StubDimension(reachable=None, distances={1: 0, 2: math.inf})
    second = StubDimension(reachable=None, distances={'p': 0, 'q': 1})
    index = ForbiddenBehaviourIndex([first, second], [(1, 'p'), (2, 'q')])
    # unfilled: (1,'q') at 0+1, (2,'p') unreachable
    assert index.h_attract({}) == 1


# --- BFWS -----------------------------------------------------------------


@pytest.mark.parametrize("heuristic", ['attract', 'coverage', 'none'])
def test_bfws_finds_all_behaviours_under_every_heuristic(heuristic):
    config = SearchConfig(search='bfws', monitor='dfa', heuristic=heuristic)
    _, _, behaviours = solve(GraphEnv, graph_dimensions, 2, config)
    assert len(behaviours) == 2


def test_bfws_uses_the_goal_count_partition_when_available():
    """TokenOrdering exposes unachieved_goal_count, exercising the ⟨w, #g,
    h_B⟩ ordering; without a goal signal the coordinate is constant. Either
    way every behaviour must be found."""
    config = SearchConfig(search='bfws', monitor='dfa')
    _, _, with_goal_signal = solve(TokenEnv, token_dimensions, 2, config)
    _, _, without_goal_signal = solve(GraphEnv, graph_dimensions, 2, config)
    assert len(with_goal_signal) == 2
    assert len(without_goal_signal) == 2


def test_bfws_matches_iw_on_the_paper_comparison():
    """The ThreeRouteEnv separation (forbid cost-2, forced onto cost-3) must
    survive the search swap."""
    config = SearchConfig(search='bfws', monitor='dfa')
    env = ThreeRouteEnv()
    plans = ForbiddenBehaviorLTLPlanner(env, [CostBoundTreeSearch({"env": env})], config=config).plan(2)
    assert sorted(len(plan.actions) for plan in plans) == [2, 3]


# --- the corrected novelty rule -------------------------------------------


def expansion_ladder(novelty_rule):
    """Expansions per width on a prune-free search of RevisitEnv, whose
    solution revisits a state (GraphEnv's monotone visited_* literals would
    mask the difference between the rules)."""
    env = RevisitEnv()
    planner = IWPlanner(env, 1000, lambda info: {}, SearchConfig(novelty_rule=novelty_rule))
    planner.stats = {'expansions': 0, 'generated': 0, 'expansions_by_i': {}}
    for i in (1, 2, 3):
        planner.__bfs__(i, lambda trace: False, 10**6)
    return planner.stats['expansions_by_i']


def test_corrected_novelty_is_monotone_in_i():
    ladder = expansion_ladder('standard')
    assert ladder[1] <= ladder[2] <= ladder[3]


def test_legacy_novelty_shrinks_as_i_grows():
    """The documented inversion (docs/05): the legacy rule prunes MORE at
    larger i. Kept as the default because the published numbers used it."""
    ladder = expansion_ladder('legacy')
    assert ladder[2] < ladder[1]


def test_corrected_novelty_finds_the_revisit_plan():
    """RevisitEnv needs a step back through an already-seen state — invisible
    to the legacy rule (the strict xfail in test_known_issues.py), found at
    width 2 by the corrected rule."""
    env = RevisitEnv()
    config = SearchConfig(novelty_rule='standard')
    plans = ForbiddenBehaviorLTLPlanner(env, [CostBoundTreeSearch({"env": env})], config=config).plan(1)
    assert len(plans) == 1
    assert [str(a) for a in next(iter(plans)).actions] == [
        "move(hall)", "move(key_room)", "move(hall)", "move(door)"]


# --- statistics -----------------------------------------------------------


def test_statistics_report_effort_per_behaviour_and_budget():
    planner, _, _ = solve(GraphEnv, graph_dimensions, 2, None)
    stats = planner.statistics()
    assert stats['behaviours_found'] == 2
    assert stats['plans_found'] == 2
    assert stats['expansions'] > 0
    assert stats['expansions_per_behaviour'] == stats['expansions'] / 2
    assert stats['plans_per_1000_expansions'] > 0
    assert stats['wall_clock_seconds'] > 0


def test_statistics_survive_an_unsolvable_search():
    env = GraphEnv()
    planner = ForbiddenBehaviorLTLPlanner(env, graph_dimensions(env))
    planner.plan(5)  # exhausts at 2 behaviours
    stats = planner.statistics()
    assert stats['behaviours_found'] == 2
    assert stats['expansions_per_behaviour'] is not None


# --- flag validation ------------------------------------------------------


def test_unknown_flag_values_are_rejected():
    with pytest.raises(ValueError):
        SearchConfig(search='dfs')
    with pytest.raises(ValueError):
        SearchConfig(monitor='nfa')
    with pytest.raises(ValueError):
        SearchConfig(novelty_rule='inverted')
    with pytest.raises(ValueError):
        SearchConfig(heuristic='repel')


def test_behaviour_space_accepts_a_config():
    env = GraphEnv()
    space = BehaviorSpaceLTL(env, graph_dimensions(env), config=SearchConfig(search='bfws'))
    from behaviour_planning_ltl.bss.tree_search_planners.bfws_planner import BFWSPlanner
    assert isinstance(space.solver, BFWSPlanner)
