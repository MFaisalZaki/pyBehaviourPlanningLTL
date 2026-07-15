"""How traces become LTLf: atom naming, merging, and behaviour extraction."""

import pytest

from behaviour_planning_ltl.bss.behaviour_space import BehaviorSpaceLTL
from behaviour_planning_ltl.bss.features.base import DimensionConstructorTreeSearch
from behaviour_planning_ltl.bss.features.cost_bound import CostBoundTreeSearch
from behaviour_planning_ltl.bss.features.resources import ResourcesTreeSearch

from conftest import Move, RouteTreeSearch, make_plan


def test_cost_dimension_encodes_plan_length_as_an_atom(env):
    space = BehaviorSpaceLTL(env, [CostBoundTreeSearch({"env": env})])

    behaviour = space.plan_behaviour(make_plan(env, ["b1", "depot"]))

    # Cost is a proposition name, not a number: there is no arithmetic in LTLf.
    assert behaviour == "FG(cost_is_2 & plan_found_cdts)"


def test_cost_atom_tracks_the_actual_plan_length(env):
    space = BehaviorSpaceLTL(env, [CostBoundTreeSearch({"env": env})])

    behaviour = space.plan_behaviour(make_plan(env, ["a1", "a2", "depot"]))

    assert "cost_is_3" in behaviour


def test_behaviour_is_false_when_there_are_no_dimensions(env):
    """No dimensions means no behaviour to speak of — the naive baseline."""
    space = BehaviorSpaceLTL(env, [])

    assert space.plan_behaviour(make_plan(env, ["b1", "depot"])) == "false"


def test_behaviour_conjoins_every_dimension(env):
    space = BehaviorSpaceLTL(env, [RouteTreeSearch({"env": env}), CostBoundTreeSearch({"env": env})])

    behaviour = space.plan_behaviour(make_plan(env, ["b1", "depot"]))

    assert behaviour == (
        "FG(!visited_a1 & !visited_a2 & visited_b1 & plan_found_rts)"
        " & FG(cost_is_2 & plan_found_cdts)"
    )


def test_plan_behaviour_simulates_when_the_state_trace_is_empty(env):
    """A plan carrying no state trace gets one via env.simulate()."""
    plan = make_plan(env, ["b1", "depot"])
    assert plan.state_trace == []

    space = BehaviorSpaceLTL(env, [CostBoundTreeSearch({"env": env})])
    space.plan_behaviour(plan)

    assert [state.at for state in plan.state_trace] == ["start", "b1", "depot"]


def test_action_atoms_are_sanitised_and_indexed(env):
    space = BehaviorSpaceLTL(env, [])

    assert space.rename_action(0, Move("b1")) == "action_move_b1_0"
    assert space.rename_action(3, Move("depot")) == "action_move_depot_3"


def test_check_attaches_action_atoms_to_each_plan(env):
    from collections import defaultdict

    space = BehaviorSpaceLTL(env, [CostBoundTreeSearch({"env": env})])

    plans = space.check(defaultdict(list), 1, timeout=10, memorylimit=1)

    assert plans, "the toy env is solvable"
    assert plans[0].actions_sequence_ltl == [
        f"action_{str(a).replace('(', '_').replace(')', '_')}{i}".lower()
        for i, a in enumerate(plans[0].actions)
    ]


def test_trace_entries_are_merged_across_all_dimensions(env):
    """Each ltl_trace entry carries every dimension's atoms plus the action_* atoms.

    This is the trap behind docs/02: a dimension that reads all of ltl_trace[-1]
    leaks other dimensions' atoms into its own formula.
    """
    seen = {}

    class SpyTreeSearch(DimensionConstructorTreeSearch):
        def __init__(self, additional_information):
            super().__init__("SpyTreeSearch", additional_information)

        def extract_ltl(self, t, action_trace, states_trace):
            return {"spy_atom": True}

        def extract_behaviour_ltl(self, action_trace, ltl_trace):
            seen.update(ltl_trace[-1])
            return "true"

    space = BehaviorSpaceLTL(env, [SpyTreeSearch({"env": env}), CostBoundTreeSearch({"env": env})])
    space.plan_behaviour(make_plan(env, ["b1", "depot"]))

    assert "spy_atom" in seen, "its own atom"
    assert "cost_is_2" in seen, "another dimension's atom"
    assert "action_move_b1_0" in seen, "an auto-injected action atom"


@pytest.mark.parametrize(
    "dimension_cls, expected",
    [
        (CostBoundTreeSearch, "plan_found_cdts"),  # CostDimensionTreeSearch
        (RouteTreeSearch, "plan_found_rts"),  # RouteTreeSearch
    ],
)
def test_plan_found_atom_is_built_from_the_capitals_of_the_name(env, dimension_cls, expected):
    assert dimension_cls({"env": env}).plan_found_str == expected


def test_dimensions_sharing_capitals_collide_on_the_plan_found_atom(env):
    """A real footgun: ResourcesTreeSearch and RouteTreeSearch both reduce to 'rts'."""
    resources = ResourcesTreeSearch({"env": env, "resourceslist": []})
    route = RouteTreeSearch({"env": env})

    assert resources.plan_found_str == route.plan_found_str == "plan_found_rts"
