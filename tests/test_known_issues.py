"""The IW novelty rule, pinned.

The corrected test now exists — `SearchConfig(novelty_rule='standard')` finds
the revisit plan below (see test_search_configs.py) and makes width increases
actually widen — but the DEFAULT remains the legacy rule, deliberately:
changing it would change which plans the planner finds and therefore the
published results. See docs/05-troubleshooting.md#cause-the-iw-novelty-rule-is-inverted.

The strict xfail therefore pins the *default* configuration's behaviour: the
planner as shipped still cannot find a plan that must revisit a state. If the
default ever flips, this test turns into a failure and forces the decision to
be recorded here.
"""

import pytest

from behaviour_planning_ltl.bss.features.cost_bound import CostBoundTreeSearch
from behaviour_planning_ltl.fbi.planner import ForbiddenBehaviorLTLPlanner

from conftest import RevisitEnv, bfs_reaches_goal


def test_revisit_problem_is_genuinely_solvable():
    """Guards the xfail below: the plan exists, so failing to find it is the search's fault
    and not a broken fixture."""
    actions = bfs_reaches_goal(RevisitEnv())

    assert [str(a) for a in actions] == ["move(hall)", "move(key_room)", "move(hall)", "move(door)"]


@pytest.mark.xfail(
    strict=True,
    reason="The DEFAULT novelty rule is still the legacy one (iw_planner.py), which prunes "
    "successors adding fewer than i new literals, so a step back to an already-seen state "
    "is never allowed and a larger i searches less rather than more. The corrected rule is "
    "available behind SearchConfig(novelty_rule='standard') — "
    "test_search_configs.py::test_corrected_novelty_finds_the_revisit_plan proves it finds "
    "this exact plan — but the default preserves the published results. Same root cause as "
    "PDDLEnvGripper-v0.",
)
def test_finds_a_plan_that_must_revisit_a_state():
    env = RevisitEnv()

    plans = ForbiddenBehaviorLTLPlanner(env, [CostBoundTreeSearch({"env": env})]).plan(1)

    assert len(plans) == 1
