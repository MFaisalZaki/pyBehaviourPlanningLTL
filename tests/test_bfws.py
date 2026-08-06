"""BFWS and the corrected novelty rule: the flagged search paths that are *supposed* to
find more than the published planner does."""

from collections import defaultdict

import pytest

from behaviour_planning_ltl.bss.behaviour_space import BehaviorSpaceLTL
from behaviour_planning_ltl.bss.features.cost_bound import CostBoundTreeSearch
from behaviour_planning_ltl.bss.search_config import SearchConfig
from behaviour_planning_ltl.fbi.planner import ForbiddenBehaviorLTLPlanner

from conftest import (
    GoalCountGraphEnv,
    GraphEnv,
    RevisitEnv,
    RouteTreeSearch,
    ThreeRouteEnv,
    bfs_reaches_goal,
)


def graph_dims(env):
    return [RouteTreeSearch({"env": env}), CostBoundTreeSearch({"env": env})]


def behaviours_of(plans):
    return {plan.behaviour for plan in plans}


class TestBFWSFindsWhatIWFinds:
    def test_finds_both_routes_without_goal_signal(self):
        """GraphEnv exposes no goal count: the open list degrades to <w_cell, h_B>."""
        env = GraphEnv()
        plans = ForbiddenBehaviorLTLPlanner(env, graph_dims(env), config=SearchConfig(planner="bfws")).plan(2)

        assert len(plans) == 2
        assert len(behaviours_of(plans)) == 2

    def test_finds_both_routes_with_goal_signal(self):
        """GoalCountGraphEnv provides unachieved_goals, enabling <w, #g, h_B>."""
        env = GoalCountGraphEnv()
        plans = ForbiddenBehaviorLTLPlanner(env, graph_dims(env), config=SearchConfig(planner="bfws")).plan(2)

        assert len(plans) == 2
        assert len(behaviours_of(plans)) == 2

    def test_same_behaviour_set_as_default_iw(self):
        def run(config):
            env = GraphEnv()
            return behaviours_of(ForbiddenBehaviorLTLPlanner(env, graph_dims(env), config=config).plan(2))

        assert run(SearchConfig(planner="bfws")) == run(None)


class TestBFWSRecoversWhatIWLoses:
    def test_revisit_plan_found(self):
        """The plan must pass back through an already-seen state — exactly what the
        published rule prunes (the RevisitEnv xfail in test_known_issues.py). BFWS's
        correct partitioned novelty never discards, so it finds the plan."""
        env = RevisitEnv()
        assert bfs_reaches_goal(env), "fixture sanity"

        plans = ForbiddenBehaviorLTLPlanner(
            env, [CostBoundTreeSearch({"env": env})], config=SearchConfig(planner="bfws")
        ).plan(1)

        assert len(plans) == 1
        assert [str(a) for a in next(iter(plans)).actions] == [
            "move(hall)", "move(key_room)", "move(hall)", "move(door)",
        ]


class TestArchiveMode:
    def test_one_search_fills_many_cells(self):
        """collect='archive': newly found behaviours are forbidden on the fly, so one
        search returns k behaviourally distinct plans instead of k searches."""
        env = ThreeRouteEnv()
        config = SearchConfig(planner="bfws", collect="archive")
        planner = ForbiddenBehaviorLTLPlanner(env, [CostBoundTreeSearch({"env": env})], config=config)
        plans = planner.plan(2)

        assert sorted(len(p.actions) for p in plans) == [2, 3]
        assert len(behaviours_of(plans)) == 2
        assert planner.behaviour_space.metrics.searches == 1

    def test_default_needs_one_search_per_behaviour(self):
        env = ThreeRouteEnv()
        planner = ForbiddenBehaviorLTLPlanner(env, [CostBoundTreeSearch({"env": env})])
        plans = planner.plan(2)

        assert len(behaviours_of(plans)) == 2
        assert planner.behaviour_space.metrics.searches == 2

    @pytest.mark.parametrize("heuristic", ["coverage", "attract"])
    def test_heuristics_do_not_cost_completeness(self, heuristic):
        env = ThreeRouteEnv()
        config = SearchConfig(planner="bfws", collect="archive", heuristic=heuristic)
        plans = ForbiddenBehaviorLTLPlanner(env, [CostBoundTreeSearch({"env": env})], config=config).plan(2)

        assert sorted(len(p.actions) for p in plans) == [2, 3]

    def test_archive_dedups_within_one_search(self):
        """ThreeRouteEnv has two cost-2 routes; archive mode must return only one of
        them when asked for distinct behaviours."""
        env = ThreeRouteEnv()
        config = SearchConfig(planner="bfws", collect="archive")
        plans = ForbiddenBehaviorLTLPlanner(env, [CostBoundTreeSearch({"env": env})], config=config).plan(3)

        assert len(behaviours_of(plans)) == 2  # cost 2 and cost 3; the space is exhausted


class TestStandardNoveltyIW:
    """The corrected rule on the IW path (novelty_rule='standard'), kept behind a flag
    defaulting to the published rule."""

    def test_solves_revisit_env(self):
        """The known-issue case: the fix exists behind the flag; the default keeps the
        strict xfail in test_known_issues.py standing."""
        env = RevisitEnv()
        config = SearchConfig(novelty_rule="standard")
        plans = ForbiddenBehaviorLTLPlanner(env, [CostBoundTreeSearch({"env": env})], config=config).plan(1)

        assert len(plans) == 1

    def _solutions_at_width(self, env_cls, i):
        env = env_cls()
        space = BehaviorSpaceLTL(env, [CostBoundTreeSearch({"env": env})], config=SearchConfig(novelty_rule="standard"))
        space.assumptions = defaultdict(list)
        pruner = space.__build_pruner__("behaviours")
        solutions = space.solver.__bfs_configured__(i, pruner, 99, None)
        return {tuple(map(str, s.actions)) for s in solutions}

    def test_corrected_novelty_is_monotone_in_i(self):
        """Standard IW(i) admits strictly more as i grows — the property the published
        rule inverts (larger i used to search less)."""
        for env_cls in (GraphEnv, RevisitEnv):
            narrower = self._solutions_at_width(env_cls, 1)
            wider = self._solutions_at_width(env_cls, 2)
            assert narrower <= wider, env_cls.__name__

        assert self._solutions_at_width(GraphEnv, 1) < self._solutions_at_width(GraphEnv, 2), (
            "GraphEnv's second depot plan repeats every atom, so it only appears at width 2"
        )

    def test_width_iteration_reaches_the_revisit_plan(self):
        """RevisitEnv needs width 2 (the revisit state repeats both atoms singly but the
        pair is new); the corrected outer loop must get there by widening."""
        assert self._solutions_at_width(RevisitEnv, 1) == set()
        assert self._solutions_at_width(RevisitEnv, 2) == {
            ("move(hall)", "move(key_room)", "move(hall)", "move(door)"),
        }


class TestMetricsReport:
    def test_report_shape_and_consistency(self, env, dimensions):
        planner = ForbiddenBehaviorLTLPlanner(env, dimensions)
        planner.plan(2)
        report = planner.metrics_report()

        assert report["behaviours_found"] == 2
        assert report["plans_found"] == 2
        assert report["simulator_calls"] > 0
        assert report["simulator_calls"] == (
            report["successor_expansions"] + report["resets"] + report["simulate_calls"]
        )
        assert report["simulator_calls_per_behaviour"] == pytest.approx(report["simulator_calls"] / 2)
        assert report["plans_per_1k_simulator_calls"] == pytest.approx(2000 / report["simulator_calls"])

    def test_archive_mode_spends_fewer_calls_per_behaviour(self):
        def calls_per_behaviour(config):
            env = ThreeRouteEnv()
            planner = ForbiddenBehaviorLTLPlanner(env, [CostBoundTreeSearch({"env": env})], config=config)
            planner.plan(2)
            return planner.metrics_report()["simulator_calls_per_behaviour"]

        archive = calls_per_behaviour(SearchConfig(planner="bfws", collect="archive"))
        default = calls_per_behaviour(None)
        assert archive <= default
