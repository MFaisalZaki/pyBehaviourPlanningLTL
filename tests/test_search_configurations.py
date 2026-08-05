"""The flagged search modes: every one must reproduce the default output where it
claims equivalence, and demonstrably fix what it claims to fix elsewhere.

The default SearchConfig() is pinned by the pre-existing tests (test_planner.py);
this file covers the opt-ins from docs/06-search-configuration.md.
"""

from collections import defaultdict

import pytest

from behaviour_planning_ltl.bss.behaviour_space import BehaviorSpaceLTL
from behaviour_planning_ltl.bss.features.base import DimensionConstructorTreeSearch, TOP
from behaviour_planning_ltl.bss.features.cost_bound import CostBoundTreeSearch
from behaviour_planning_ltl.bss.search_config import SearchConfig
from behaviour_planning_ltl.bss.tree_search_planners.bfws_planner import discover_goal_literals
from behaviour_planning_ltl.bss.value_space import BehaviourValueEngine
from behaviour_planning_ltl.fbi.planner import ForbiddenBehaviorLTLPlanner

from conftest import GraphEnv, Move, RevisitEnv, RouteTreeSearch, ThreeRouteEnv, route_of


# ---------------------------------------------------------------------------
# Purpose-built environments
# ---------------------------------------------------------------------------

class PositionState:
    """Literals carry only the current position, so different histories converge
    on identical literals — the closed-list trap."""

    def __init__(self, at):
        self.at = at
        self.literals = frozenset({f"at_{at}"})

    def __repr__(self):
        return f"PositionState({self.at})"


class PositionEnv:
    EDGES = {}
    GOAL = None

    def reset(self):
        return PositionState("start"), {}

    def successors(self, state):
        return [(Move(d), PositionState(d)) for d in self.EDGES[state.at]]

    def is_goal(self, state):
        return state.at == self.GOAL if isinstance(self.GOAL, str) else state.at in self.GOAL

    def is_terminal(self, state):
        return False

    def simulate(self, actions):
        state, _ = self.reset()
        trace = [state]
        for action in actions:
            state = PositionState(action.destination)
            trace.append(state)
        return trace


class ConvergeEnv(PositionEnv):
    """Two prefixes meet on identical literals, then share the only road to the
    depot. Which prefix survives matters to the behaviour monitor, not to the
    physical state:

        start ──> p1 ──┐
          │            ├──> meet ──> x ──> depot
          └────> p2 ───┘
    """

    EDGES = {"start": ["p1", "p2"], "p1": ["meet"], "p2": ["meet"],
             "meet": ["x"], "x": ["depot"], "depot": []}
    GOAL = "depot"


class PassThroughEnv(PositionEnv):
    """start -> g1 -> g2 with *both* g1 and g2 goals: the cost-2 plan must pass
    through the goal its cost-1 sibling ends at."""

    EDGES = {"start": ["g1"], "g1": ["g2"], "g2": []}
    GOAL = ("g1", "g2")


class PositionTreeSearch(DimensionConstructorTreeSearch):
    """Exposes at_* atoms so behaviours can talk about the route taken."""

    POSITIONS = ["p1", "p2", "meet", "x", "depot", "g1", "g2"]

    def __init__(self, additional_information):
        super().__init__("PositionTreeSearch", additional_information)

    def extract_ltl(self, t, action_trace, states_trace):
        atoms = {f"at_{p}": (f"at_{p}" in states_trace.literals) for p in self.POSITIONS}
        atoms[self.plan_found_str] = self.env.is_goal(states_trace)
        return atoms

    def extract_behaviour_ltl(self, action_trace, ltl_trace):
        visited = sorted(
            {atom for entry in ltl_trace for atom, value in entry.items()
             if value and atom.startswith("at_")}
        )
        formula = f"F({' & '.join(visited)})" if visited else "true"
        self.var_domain_values.add(formula)
        return formula


def plan_behaviours(env, dimensions, k, config=None):
    planner = ForbiddenBehaviorLTLPlanner(env, dimensions, config=config)
    plans = planner.plan(k)
    return {p.behaviour for p in plans}, planner


def graph_dimensions(env):
    return [RouteTreeSearch({"env": env}), CostBoundTreeSearch({"env": env})]


# ---------------------------------------------------------------------------
# §1 — DFA monitor
# ---------------------------------------------------------------------------

class TestDfaMonitor:
    def test_reproduces_default_output_on_graph(self):
        base, _ = plan_behaviours(GraphEnv(), graph_dimensions(GraphEnv()), 2)
        env = GraphEnv()
        got, planner = plan_behaviours(env, graph_dimensions(env), 2,
                                       SearchConfig(behaviour_monitor="dfa"))
        assert got == base
        assert sorted(route_of(p) for p in planner.plan_set) == [
            ("move(a1)", "move(a2)", "move(depot)"),
            ("move(b1)", "move(depot)"),
        ]

    def test_reproduces_default_output_on_three_routes(self):
        base, _ = plan_behaviours(ThreeRouteEnv(), [CostBoundTreeSearch({"env": ThreeRouteEnv()})], 2)
        env = ThreeRouteEnv()
        got, _ = plan_behaviours(env, [CostBoundTreeSearch({"env": env})], 2,
                                 SearchConfig(behaviour_monitor="dfa"))
        assert got == base == {
            "FG(cost_is_2 & plan_found_cdts)",
            "FG(cost_is_3 & plan_found_cdts)",
        }

    def test_monitor_mode_never_reevaluates_the_prefix(self):
        """The whole point: formula-mode truth() over the prefix is replaced by
        per-step monitor advances, so the trace-based callback goes uncalled."""
        def count_prefix_reevaluations(config):
            env = GraphEnv()
            planner = ForbiddenBehaviorLTLPlanner(env, graph_dimensions(env), config=config)
            space = planner.behaviour_space
            calls = []
            original = space.__check_assumptions__

            def spy(trace):
                calls.append(trace)
                return original(trace)

            # Trailing double underscores are exempt from name mangling, so the
            # instance attribute shadows the method check() passes to the solver.
            space.__check_assumptions__ = spy
            planner.plan(2)
            return calls

        assert count_prefix_reevaluations(SearchConfig()) != [], (
            "sanity: formula mode does re-evaluate prefixes, so the spy must see calls"
        )
        assert count_prefix_reevaluations(SearchConfig(behaviour_monitor="dfa")) == [], (
            "dfa mode must not fall back to truth(trace)"
        )


class TestClosedListKey:
    FORBID_P1_AND_X = "(F(at_p1) & F(at_x))"

    def check_with(self, config):
        env = ConvergeEnv()
        space = BehaviorSpaceLTL(env, [PositionTreeSearch({"env": env})], config=config)
        assumptions = defaultdict(list)
        assumptions["behaviours"].append(self.FORBID_P1_AND_X)
        return space.check(assumptions, 1)

    def test_literals_key_drops_the_reachable_behaviour(self):
        """The p1-prefix reaches `meet` first and claims its literals; the p2-prefix
        is discarded, and the survivor's continuation dies on the forbidden
        behaviour at x. The physical closed list loses a reachable behaviour."""
        assert self.check_with(SearchConfig(behaviour_monitor="dfa")) == []

    def test_literals_q_key_recovers_it(self):
        """S × Q: the same literals under a different monitor state is a different
        node, so the p2-prefix survives and reaches the depot through x."""
        plans = self.check_with(SearchConfig(behaviour_monitor="dfa", closed_list="literals_q"))
        assert len(plans) == 1
        assert route_of(plans[0]) == ("move(p2)", "move(meet)", "move(x)", "move(depot)")


class TestTrapPruning:
    def test_legacy_cut_loses_pass_through_behaviours(self):
        env = PassThroughEnv()
        base, _ = plan_behaviours(env, [CostBoundTreeSearch({"env": env})], 2)
        assert base == {"FG(cost_is_1 & plan_found_cdts)"}, (
            "the subtree cut at g1 hides the cost-2 plan behind it"
        )

    def test_trap_cut_recovers_them(self):
        env = PassThroughEnv()
        got, _ = plan_behaviours(env, [CostBoundTreeSearch({"env": env})], 2,
                                 SearchConfig(behaviour_monitor="dfa", trap_pruning=True))
        assert got == {"FG(cost_is_1 & plan_found_cdts)", "FG(cost_is_2 & plan_found_cdts)"}

    def test_trap_cut_finds_no_fewer_behaviours_than_legacy(self):
        env = ThreeRouteEnv()
        base, _ = plan_behaviours(env, [CostBoundTreeSearch({"env": env})], 2)
        env = ThreeRouteEnv()
        got, _ = plan_behaviours(env, [CostBoundTreeSearch({"env": env})], 2,
                                 SearchConfig(behaviour_monitor="dfa", trap_pruning=True))
        assert got == base

    def test_trap_never_fires_for_fg_guarded_behaviours(self):
        """The encoded caveat: the DFA alphabet is free, so FG(... & plan_found_*)
        is never inevitable and the sound cut cannot fire early for it."""
        env = ThreeRouteEnv()
        _, planner = plan_behaviours(env, [CostBoundTreeSearch({"env": env})], 2,
                                     SearchConfig(behaviour_monitor="dfa", trap_pruning=True))
        assert planner.behaviour_space.metrics.get("trap_pruned", 0) == 0

    def test_trap_fires_for_upward_closed_behaviours_and_stays_sound(self):
        """Forbidding F(at_p1) traps every node that has passed p1 — all its
        completions satisfy the behaviour — while the p2 route must survive."""
        env = ConvergeEnv()
        space = BehaviorSpaceLTL(env, [PositionTreeSearch({"env": env})],
                                 config=SearchConfig(behaviour_monitor="dfa", trap_pruning=True))
        assumptions = defaultdict(list)
        assumptions["behaviours"].append("(F(at_p1))")
        plans = space.check(assumptions, 1)

        assert space.solver.last_search_stats["trap_pruned"] > 0
        assert len(plans) == 1
        assert "move(p1)" not in route_of(plans[0])


# ---------------------------------------------------------------------------
# §2 — reachable values and h_B
# ---------------------------------------------------------------------------

class SpyTreeSearch(DimensionConstructorTreeSearch):
    """A custom dimension that has not implemented the value hooks."""

    def __init__(self, additional_information):
        super().__init__("SpyTreeSearch", additional_information)

    def extract_ltl(self, t, action_trace, states_trace):
        return {"spy_atom": True}

    def extract_behaviour_ltl(self, action_trace, ltl_trace):
        return "true"


class TestValueMachinery:
    def test_default_reachable_values_is_top(self):
        env = GraphEnv()
        dim = SpyTreeSearch({"env": env})
        assert not dim.supports_values()
        assert dim.reachable_values(dim.initial_value_state()) is TOP
        assert TOP.contains(("anything",)) and TOP.size() is None

    def test_top_dimensions_leave_pruning_decisions_unchanged(self):
        env = GraphEnv()
        dims = [SpyTreeSearch({"env": env}), CostBoundTreeSearch({"env": env})]
        base, _ = plan_behaviours(GraphEnv(), [SpyTreeSearch({"env": GraphEnv()}),
                                               CostBoundTreeSearch({"env": GraphEnv()})], 2)
        got, planner = plan_behaviours(env, dims, 2, SearchConfig(value_pruning=True))
        assert got == base
        assert planner.behaviour_space.metrics.get("value_pruned", 0) == 0, (
            "a TOP dimension keeps the joint cell wildcarded, so the subset prune must not fire"
        )

    def test_value_pruning_preserves_output_and_fires_with_a_horizon(self):
        base, _ = plan_behaviours(ThreeRouteEnv(),
                                  [CostBoundTreeSearch({"env": ThreeRouteEnv()})], 3)
        env = ThreeRouteEnv()
        got, planner = plan_behaviours(
            env, [CostBoundTreeSearch({"env": env, "horizon": 3})], 3,
            SearchConfig(value_pruning=True))
        assert got == base
        assert planner.behaviour_space.metrics.get("value_pruned", 0) > 0, (
            "with costs 2 and 3 forbidden and horizon 3, [2,3] ⊆ F must fire"
        )

    def test_without_horizon_cost_never_saturates(self):
        """Cost prunes late by its nature: [cost(n), ∞) is never contained in a
        finite forbidden set."""
        env = ThreeRouteEnv()
        _, planner = plan_behaviours(env, [CostBoundTreeSearch({"env": env})], 3,
                                     SearchConfig(value_pruning=True))
        assert planner.behaviour_space.metrics.get("value_pruned", 0) == 0

    def engine(self, env, behaviours, horizon=None):
        info = {"env": env} if horizon is None else {"env": env, "horizon": horizon}
        return BehaviourValueEngine([CostBoundTreeSearch(info)], behaviours)

    def test_coverage_one_recovers_the_hard_prune(self):
        """h_B = 1 *is* the subset prune — one construction with a threshold."""
        env = ThreeRouteEnv()
        engine = self.engine(env, ["(FG(cost_is_2 & plan_found_cdts))",
                                   "(FG(cost_is_3 & plan_found_cdts))"], horizon=3)
        states = engine.initial_states()          # cost 0: R = [0..3], half forbidden
        assert engine.coverage(states) == pytest.approx(0.5)
        assert not engine.prune(states)

        at_two = (2,)                              # R = [2..3]: fully forbidden
        assert engine.coverage(at_two) == pytest.approx(1.0)
        assert engine.prune(at_two)

    def test_attraction_names_the_nearest_unfilled_cell(self):
        env = ThreeRouteEnv()
        engine = self.engine(env, ["(FG(cost_is_2 & plan_found_cdts))"])
        distance, cell = engine.attraction((2,))
        assert (distance, cell) == (1, (3,)), "cost 2 is filled, cost 3 is one step away"
        distance, cell = engine.attraction((0,))
        assert (distance, cell) == (0, (0,)), "nothing forbids cost 0 yet"

    def test_unparseable_behaviours_are_left_out_of_f(self):
        env = ThreeRouteEnv()
        engine = self.engine(env, ["(some custom formula)"])
        assert engine.forbidden_cells == set(), "sound direction: prune less, never more"


# ---------------------------------------------------------------------------
# §3 — the corrected novelty rule and BFWS
# ---------------------------------------------------------------------------

class TestStandardNovelty:
    def config(self):
        return SearchConfig(novelty_rule="standard")

    def test_matches_default_output_where_width_one_suffices(self):
        base, _ = plan_behaviours(GraphEnv(), graph_dimensions(GraphEnv()), 2)
        env = GraphEnv()
        got, _ = plan_behaviours(env, graph_dimensions(env), 2, self.config())
        assert got == base

    def test_finds_the_plan_that_must_revisit_a_state(self):
        """The known issue (docs/05, test_known_issues.py) under the corrected
        rule: gripper-shaped revisits resolve at width 2."""
        env = RevisitEnv()
        got, planner = plan_behaviours(env, [CostBoundTreeSearch({"env": env})], 1, self.config())
        assert len(got) == 1
        plan = next(iter(planner.plan_set))
        assert [str(a) for a in plan.actions] == [
            "move(hall)", "move(key_room)", "move(hall)", "move(door)"]
        assert planner.behaviour_space.solver.i == 2

    def test_widening_is_monotone(self):
        """The corrected rule must search *more* as i grows — the inversion the
        legacy rule pins in test_known_issues.py."""
        env = RevisitEnv()
        space = BehaviorSpaceLTL(env, [CostBoundTreeSearch({"env": env})], config=self.config())
        space.assumptions = defaultdict(list)
        space.__configure_solver__()

        never_prune = lambda trace: False
        narrow = space.solver.__bfs__(1, never_prune, 1)
        narrow_stats = dict(space.solver.last_search_stats)
        wide = space.solver.__bfs__(2, never_prune, 1)
        wide_stats = dict(space.solver.last_search_stats)

        assert narrow == [] and len(wide) == 1
        assert wide_stats["expanded"] >= narrow_stats["expanded"]
        assert wide_stats["novelty_pruned"] <= narrow_stats["novelty_pruned"]


class TestBfws:
    def test_matches_default_behaviours_on_the_toy_envs(self):
        for env_cls, dims in [(GraphEnv, graph_dimensions),
                              (ThreeRouteEnv, lambda e: [CostBoundTreeSearch({"env": e})])]:
            base, _ = plan_behaviours(env_cls(), dims(env_cls()), 2)
            env = env_cls()
            got, _ = plan_behaviours(env, dims(env), 2, SearchConfig(search="bfws"))
            assert got == base, env_cls.__name__

    def test_novelty_orders_instead_of_filtering(self):
        """RevisitEnv needs no width iteration at all: the non-novel step back to
        the hall is deprioritised, not discarded."""
        env = RevisitEnv()
        got, _ = plan_behaviours(env, [CostBoundTreeSearch({"env": env})], 1,
                                 SearchConfig(search="bfws"))
        assert len(got) == 1

    def test_toy_envs_have_no_goal_structure_so_the_fallback_key_runs(self):
        assert discover_goal_literals(GraphEnv()) is None

    def test_heuristics_preserve_the_behaviour_set(self):
        for heuristic in ("coverage", "attract"):
            env = ThreeRouteEnv()
            got, _ = plan_behaviours(env, [CostBoundTreeSearch({"env": env})], 2,
                                     SearchConfig(search="bfws", behaviour_monitor="dfa",
                                                  heuristic=heuristic))
            assert got == {"FG(cost_is_2 & plan_found_cdts)",
                           "FG(cost_is_3 & plan_found_cdts)"}, heuristic

    def test_fill_cells_finds_the_same_behaviours_in_fewer_searches(self):
        env = ThreeRouteEnv()
        base, base_planner = plan_behaviours(env, [CostBoundTreeSearch({"env": env})], 2)
        env = ThreeRouteEnv()
        got, fill_planner = plan_behaviours(
            env, [CostBoundTreeSearch({"env": env})], 2,
            SearchConfig(search="bfws", behaviour_monitor="dfa", fill_cells_per_search=True))
        assert got == base
        assert fill_planner.metrics()["searches"] < base_planner.metrics()["searches"]


# ---------------------------------------------------------------------------
# Metrics and configuration validation
# ---------------------------------------------------------------------------

class TestMetrics:
    def test_search_effort_is_reported_per_behaviour_and_per_budget(self):
        env = GraphEnv()
        _, planner = plan_behaviours(env, graph_dimensions(env), 2)
        metrics = planner.metrics()

        assert metrics["plans_found"] == 2
        assert metrics["behaviours_found"] == 2
        assert metrics["simulator_calls"] > 0
        assert metrics["simulator_calls_per_behaviour"] == pytest.approx(
            metrics["simulator_calls"] / 2)
        assert metrics["plans_per_1k_simulator_calls"] == pytest.approx(
            2000.0 / metrics["simulator_calls"])
        assert metrics["wall_time_seconds"] is not None


class TestConfigValidation:
    @pytest.mark.parametrize("kwargs", [
        {"search": "dfs"},
        {"behaviour_monitor": "nfa"},
        {"closed_list": "everything"},
        {"novelty_rule": "quantum"},
        {"heuristic": "magnetism"},
        {"closed_list": "literals_q"},                # needs dfa
        {"trap_pruning": True},                       # needs dfa
        {"standard_max_width": 0},
    ])
    def test_incoherent_configurations_are_rejected(self, kwargs):
        with pytest.raises(ValueError):
            SearchConfig(**kwargs)
