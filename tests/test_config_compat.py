"""Flag discipline: defaults reproduce the published planner exactly, equivalence-
preserving flags change nothing observable, and the flags that are *meant* to change
results do exactly what they claim."""

import pytest

from behaviour_planning_ltl.bss.features.cost_bound import CostBoundTreeSearch
from behaviour_planning_ltl.bss.features.resources import ResourcesTreeSearch
from behaviour_planning_ltl.bss.search_config import SearchConfig
from behaviour_planning_ltl.fbi.planner import ForbiddenBehaviorLTLPlanner

from conftest import ForkJoinEnv, GraphEnv, RouteTreeSearch, ThreeRouteEnv, route_of


def run(env_cls, dims_factory, config=None, k=2):
    env = env_cls()
    planner = ForbiddenBehaviorLTLPlanner(env, dims_factory(env), config=config)
    plans = planner.plan(k)
    return {(route_of(p), p.behaviour) for p in plans}


def graph_dims(env):
    return [RouteTreeSearch({"env": env}), CostBoundTreeSearch({"env": env})]


def cost_dims(env):
    return [CostBoundTreeSearch({"env": env})]


class TestDefaultsAreLegacy:
    def test_default_config_is_marked_legacy(self):
        assert SearchConfig().is_legacy
        assert not SearchConfig(monitor="progression").is_legacy

    def test_explicit_default_config_equals_no_config(self):
        assert run(GraphEnv, graph_dims, None) == run(GraphEnv, graph_dims, SearchConfig())


class TestEquivalencePreservingFlags:
    """These flags claim identical output to the published planner; hold them to it."""

    @pytest.mark.parametrize(
        "config",
        [
            SearchConfig(monitor="progression"),
            SearchConfig(check_order="behaviour_first"),
            SearchConfig(monitor="progression", check_order="behaviour_first"),
            SearchConfig(monitor="progression", trap_prune=True),
            SearchConfig(monitor="progression", reachable_prune=True),
        ],
        ids=["progression", "behaviour-first", "both", "trap-prune", "reachable-prune"],
    )
    @pytest.mark.parametrize("env_cls, dims", [(GraphEnv, graph_dims), (ThreeRouteEnv, cost_dims)])
    def test_flag_reproduces_default_results(self, config, env_cls, dims):
        assert run(env_cls, dims, config) == run(env_cls, dims, None)


class TestConfigValidation:
    def test_state_q_requires_progression(self):
        with pytest.raises(ValueError, match="state_q"):
            SearchConfig(closed_list="state_q")

    def test_trap_prune_requires_progression(self):
        with pytest.raises(ValueError, match="trap_prune"):
            SearchConfig(trap_prune=True)

    def test_heuristic_requires_bfws(self):
        with pytest.raises(ValueError, match="bfws"):
            SearchConfig(heuristic="attract")

    def test_archive_requires_bfws(self):
        with pytest.raises(ValueError, match="archive"):
            SearchConfig(collect="archive")

    def test_bfws_implies_progression_and_state_q(self):
        config = SearchConfig(planner="bfws")
        assert config.monitor == "progression"
        assert config.closed_list == "state_q"

    def test_unknown_choice_rejected(self):
        with pytest.raises(ValueError, match="monitor"):
            SearchConfig(monitor="psychic")

    def test_from_dict_round_trip_and_unknown_field(self):
        assert SearchConfig.from_dict({"monitor": "progression"}) == SearchConfig(monitor="progression")
        with pytest.raises(ValueError, match="Unknown"):
            SearchConfig.from_dict({"monitr": "trace"})


class TestClosedListRecovery:
    """The acceptance case for (literals, q): a behaviour the published key drops."""

    def fork_dims(self, env):
        return [ResourcesTreeSearch({"env": env, "resourceslist": ForkJoinEnv.RESOURCES})]

    def test_published_key_loses_the_second_tool_behaviour(self):
        env = ForkJoinEnv()
        plans = ForbiddenBehaviorLTLPlanner(env, self.fork_dims(env)).plan(2)

        assert len(plans) == 1, "literals-only closed list merges the two picks"

    def test_state_q_key_recovers_it(self):
        env = ForkJoinEnv()
        config = SearchConfig(monitor="progression", closed_list="state_q")
        plans = ForbiddenBehaviorLTLPlanner(env, self.fork_dims(env), config=config).plan(2)

        assert len(plans) == 2
        assert {p.behaviour for p in plans} == {
            "FG(used_tool_a & !used_tool_b & plan_found_rts)",
            "FG(!used_tool_a & used_tool_b & plan_found_rts)",
        }
