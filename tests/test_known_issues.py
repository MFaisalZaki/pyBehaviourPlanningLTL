"""The one bug left standing: the IW novelty rule.

Fixing it would change which plans the planner finds and therefore the published results,
so it is a deliberate open decision rather than an oversight. See
docs/05-troubleshooting.md#cause-the-iw-novelty-rule-is-inverted.

The xfail asserts the behaviour the planner *should* have. It is strict, so if the rule is
ever changed this test turns into a failure and forces the decision to be recorded here.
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
    reason="The IW novelty rule (iw_planner.py:77) prunes successors adding fewer than i "
    "new literals, so a step back to an already-seen state is never allowed and a larger i "
    "searches less rather than more. The planner reports no plans. Same root cause as "
    "PDDLEnvGripper-v0.",
)
def test_finds_a_plan_that_must_revisit_a_state():
    env = RevisitEnv()

    plans = ForbiddenBehaviorLTLPlanner(env, [CostBoundTreeSearch({"env": env})]).plan(1)

    assert len(plans) == 1
