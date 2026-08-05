"""Flags default to the published planner; each flip changes only what it claims to.

The centrepiece is the closed-list test: the published `visited` is keyed on
state.literals alone, but the real search space is S x Q — the same physical state
reached via a different behaviour prefix is a different node. KeyDropEnv is the smallest
environment we found where that distinction costs a behaviour, and where keying visited
on (literals, q) recovers it.
"""

import pytest

from behaviour_planning_ltl.bss.features.cost_bound import CostBoundTreeSearch
from behaviour_planning_ltl.bss.search_configuration import SearchConfiguration
from behaviour_planning_ltl.fbi.planner import ForbiddenBehaviorLTLPlanner

from conftest import (
    GoalOrderDimension,
    GraphEnv,
    RouteTreeSearch,
    ThreeGoalsEnv,
    ThreeRouteEnv,
    route_of,
)


# --- configuration surface ------------------------------------------------------------


def test_default_configuration_is_the_published_planner():
    assert SearchConfiguration().is_legacy_default()
    assert SearchConfiguration() == SearchConfiguration(
        monitor="trace", closed_list="literals", prune_early=False,
        novelty_rule="legacy", search="iw", heuristic="none",
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"monitor": "nfa"},
        {"closed_list": "everything"},
        {"novelty_rule": "quantum"},
        {"search": "dfs"},
        {"heuristic": "hb"},
        {"closed_list": "literals-and-monitor"},  # needs monitor="dfa"
        {"heuristic": "hb-attract"},  # needs search="bfws"
        {"horizon": 0},
    ],
)
def test_invalid_configurations_are_rejected_loudly(kwargs):
    with pytest.raises(ValueError):
        SearchConfiguration(**kwargs)


# --- DFA mode is output-equivalent to trace mode ----------------------------------------


def run_planner(env_cls, dims_of, config, k=5):
    env = env_cls()
    planner = ForbiddenBehaviorLTLPlanner(env, dims_of(env), config=config)
    plans = planner.plan(k)
    return sorted(route_of(p) for p in plans), sorted(p.behaviour for p in plans)


DIMS = lambda env: [RouteTreeSearch({"env": env}), CostBoundTreeSearch({"env": env})]

DFA_VARIANTS = [
    SearchConfiguration(monitor="dfa"),
    SearchConfiguration(monitor="dfa", closed_list="literals-and-monitor"),
    SearchConfiguration(monitor="dfa", prune_early=True),
    SearchConfiguration(monitor="dfa", closed_list="literals-and-monitor", prune_early=True),
]


@pytest.fixture(scope="module")
def published_plans():
    """The trace-mode baseline, once per environment — every variant compares to it."""
    return {env_cls: run_planner(env_cls, DIMS, None) for env_cls in (GraphEnv, ThreeRouteEnv)}


@pytest.mark.parametrize("env_cls", [GraphEnv, ThreeRouteEnv])
@pytest.mark.parametrize("config", DFA_VARIANTS)
def test_dfa_monitoring_returns_exactly_the_published_plans(env_cls, config, published_plans):
    """Monitor acceptance equals prefix truth, so compiling must not move a single plan."""
    assert run_planner(env_cls, DIMS, config) == published_plans[env_cls]


def test_dfa_mode_handles_the_naive_baseline(env):
    plans = ForbiddenBehaviorLTLPlanner(env, [], config=SearchConfiguration(monitor="dfa")).plan(2)
    assert len(plans) == 2
    assert {plan.behaviour for plan in plans} == {"false"}


# --- the S x Q closed list -------------------------------------------------------------


class Act:
    def __init__(self, name):
        self.name = name

    def __str__(self):
        return self.name

    __repr__ = __str__

    def __eq__(self, other):
        return isinstance(other, Act) and other.name == self.name

    def __hash__(self):
        return hash(("act", self.name))


class KeyDropState:
    def __init__(self, at, goals):
        self.at = at
        self.goals = frozenset(goals)
        self.literals = frozenset({f"at_{at}"} | set(goals))

    def __repr__(self):
        return f"KeyDropState({self.at}, {sorted(self.goals)})"


class KeyDropEnv:
    """Both routes pass through `mid` with identical literals but different histories.

        start --pick_b--> broom --drop_b--> mid --get_a--> aroom --get_b--> final
          \\_____________direct____________/

    ga and gb must both hold at `final` (the goal). The direct route first achieves ga
    (order a-then-b); the detour achieves gb at `broom`, LOSES it stepping to `mid`, and
    re-achieves it at the end (order b-then-a). At `mid` the two prefixes are literal-
    identical — {at_mid} — yet only the detour can still avoid a forbidden a-then-b
    ordering: its monitor state is the trap (gb was seen first), the direct route's is
    still the initial wait state. A closed list keyed on literals alone lets whichever
    prefix arrives first (the direct one — it is shorter) shadow the other, and the
    b-then-a behaviour is lost. Keyed on (literals, q) both survive.
    """

    TRANSITIONS = {
        ("start", "direct"): ("mid", frozenset()),
        ("start", "pick_b"): ("broom", frozenset({"gb"})),
        ("broom", "drop_b"): ("mid", frozenset()),
        ("mid", "get_a"): ("aroom", frozenset({"ga"})),
        ("aroom", "get_b"): ("final", frozenset({"ga", "gb"})),
    }

    def reset(self):
        return KeyDropState("start", frozenset()), {}

    def successors(self, state):
        out = []
        for (src, action), (dst, goals) in self.TRANSITIONS.items():
            if src == state.at:
                out.append((Act(action), KeyDropState(dst, goals)))
        return out

    def is_goal(self, state):
        return {"ga", "gb"} <= state.goals

    def is_terminal(self, state):
        return False

    def simulate(self, actions):
        state, _ = self.reset()
        trace = [state]
        for action in actions:
            dst, goals = self.TRANSITIONS[(state.at, action.name)]
            state = KeyDropState(dst, goals)
            trace.append(state)
        return trace


def keydrop_behaviours(config):
    env = KeyDropEnv()
    planner = ForbiddenBehaviorLTLPlanner(env, [GoalOrderDimension({"env": env})], config=config)
    return {plan.behaviour for plan in planner.plan(2)}


def test_keydrop_fixture_reaches_mid_with_identical_literals():
    env = KeyDropEnv()
    direct = env.simulate([Act("direct")])[-1]
    detour = env.simulate([Act("pick_b"), Act("drop_b")])[-1]
    assert direct.literals == detour.literals == frozenset({"at_mid"})


def test_literals_only_closed_list_drops_the_second_behaviour():
    """The published planner loses b-then-a: this pins the leak the fix addresses (and
    guards the fixture — if this starts finding 2, the closed-list test proves nothing)."""
    assert keydrop_behaviours(None) == {"(!seen_gb U seen_ga)"}
    assert keydrop_behaviours(SearchConfiguration(monitor="dfa")) == {"(!seen_gb U seen_ga)"}


def test_literals_and_monitor_closed_list_recovers_the_dropped_behaviour():
    config = SearchConfiguration(monitor="dfa", closed_list="literals-and-monitor")
    assert keydrop_behaviours(config) == {
        "(!seen_gb U seen_ga)",
        "(!seen_ga U seen_gb)",
    }


# --- the early prune, end to end ---------------------------------------------------------


def three_goals_planner(config):
    env = ThreeGoalsEnv()
    dims = [GoalOrderDimension({"env": env}, goals=ThreeGoalsEnv.GOALS)]
    return ForbiddenBehaviorLTLPlanner(env, dims, config=config)


def test_early_prune_cuts_committed_prefixes_before_the_goal():
    """Six orderings exist. Once (a,b,c) and (a,c,b) are forbidden, any node that
    commits to 'a first' has R(n) ⊆ F and dies at depth 1 — the forbidden formulas'
    monitors cannot accept there yet (their second Until conjunct is still open)."""
    baseline = three_goals_planner(None)
    base_plans = baseline.plan(6)
    assert baseline.behaviour_space.statistics.pruned_early == 0

    early = three_goals_planner(SearchConfiguration(monitor="dfa", prune_early=True))
    early_plans = early.plan(6)

    assert {p.behaviour for p in early_plans} == {p.behaviour for p in base_plans}
    assert len({p.behaviour for p in early_plans}) == 6, "nothing a sound cut may lose"
    assert early.behaviour_space.statistics.pruned_early > 0, "and it did fire early"


def test_early_prune_saves_simulator_calls():
    baseline = three_goals_planner(None)
    baseline.plan(6)
    early = three_goals_planner(SearchConfiguration(monitor="dfa", prune_early=True))
    early.plan(6)

    assert (
        early.behaviour_space.statistics.simulator_calls
        < baseline.behaviour_space.statistics.simulator_calls
    )


# --- statistics ------------------------------------------------------------------------


def test_statistics_report_simulator_calls_per_behaviour(env, dimensions):
    planner = ForbiddenBehaviorLTLPlanner(env, dimensions)
    planner.plan(2)
    stats = planner.statistics()

    assert stats["behaviours-found"] == 2
    assert stats["plans-found"] >= 2
    assert stats["simulator-calls"] > 0
    assert stats["simulator-calls-per-behaviour"] == pytest.approx(
        stats["simulator-calls"] / stats["behaviours-found"]
    )


def test_discovery_log_supports_plans_per_budget(env, dimensions):
    planner = ForbiddenBehaviorLTLPlanner(env, dimensions)
    planner.plan(2)
    log = planner.behaviour_space.statistics.discovery_log

    assert [kind for _, kind in log].count("behaviour") == 2
    calls = [calls for calls, _ in log]
    assert calls == sorted(calls), "the log is stamped with a monotone call counter"
    total = planner.behaviour_space.statistics.simulator_calls
    assert planner.behaviour_space.statistics.plans_within_budget(total) == len(
        [k for _, k in log if k == "plan"]
    )
    assert planner.behaviour_space.statistics.plans_within_budget(0) == 0


def test_statistics_never_change_what_the_planner_returns(env, dimensions):
    with_stats = ForbiddenBehaviorLTLPlanner(env, dimensions)
    plans = with_stats.plan(2)
    assert {route_of(p) for p in plans} == {
        ("move(a1)", "move(a2)", "move(depot)"),
        ("move(b1)", "move(depot)"),
    }
