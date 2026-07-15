"""Known bugs, pinned as executable specifications.

The xfail tests assert the behaviour the planner *should* have. They are strict, so if a
fix lands they turn into failures and force this file to be updated rather than quietly
passing. See docs/05-troubleshooting.md.
"""

import pytest

from behaviour_planning_ltl.bss.features.cost_bound import CostBoundTreeSearch
from behaviour_planning_ltl.fbi.planner import ForbiddenBehaviorLTLPlanner

from conftest import GoalIsTerminalEnv, GraphEnv, RevisitEnv, UnsolvableEnv


def bfs_reaches_goal(env):
    """Ground truth, independent of the planner: is a goal reachable at all?"""
    from collections import deque

    state, _ = env.reset()
    queue, seen = deque([(state, [])]), {state.literals}
    while queue:
        current, actions = queue.popleft()
        if env.is_goal(current):
            return actions
        for action, successor in env.successors(current):
            if successor.literals in seen:
                continue
            seen.add(successor.literals)
            queue.append((successor, actions + [action]))
    return None


def test_revisit_problem_is_genuinely_solvable():
    """Guards the xfail below: the plan exists, so failing to find it is the planner's fault."""
    actions = bfs_reaches_goal(RevisitEnv())

    assert [str(a) for a in actions] == ["move(hall)", "move(key_room)", "move(hall)", "move(door)"]


@pytest.mark.xfail(
    strict=True,
    reason="IW novelty rule is inverted (iw_planner.py:77): it prunes successors adding "
    "fewer than i new literals, so revisiting a state is never allowed and larger i "
    "searches less. Same root cause as PDDLEnvGripper-v0 returning no plans.",
)
def test_finds_a_plan_that_must_revisit_a_state():
    env = RevisitEnv()

    plans = ForbiddenBehaviorLTLPlanner(env, [CostBoundTreeSearch({"env": env})]).plan(1)

    assert len(plans) == 1


@pytest.mark.xfail(
    strict=True,
    reason="An empty plan set makes the top-k pass join zero plan formulae into '' and "
    "hand the empty string to the LTLf parser, raising lark UnexpectedToken instead of "
    "returning no plans.",
)
def test_unsolvable_problem_returns_no_plans_rather_than_crashing():
    env = UnsolvableEnv()

    assert ForbiddenBehaviorLTLPlanner(env, [CostBoundTreeSearch({"env": env})]).plan(1) == set()


def test_unsolvable_problem_currently_raises_a_parse_error():
    """Characterises the bug above as it is today, so the failure mode stays visible."""
    from lark.exceptions import UnexpectedToken

    env = UnsolvableEnv()

    with pytest.raises(UnexpectedToken):
        ForbiddenBehaviorLTLPlanner(env, [CostBoundTreeSearch({"env": env})]).plan(1)


def test_goal_state_marked_terminal_is_never_recognised():
    """Documents the trap from docs/03: terminal successors are dropped before the goal
    test runs, so a goal marked terminal is unreachable — it surfaces as the empty-plan-set
    crash above rather than as a clear error."""
    from lark.exceptions import UnexpectedToken

    env = GoalIsTerminalEnv()
    assert bfs_reaches_goal(env), "the goal is reachable; only is_terminal hides it"

    with pytest.raises(UnexpectedToken):
        ForbiddenBehaviorLTLPlanner(env, [CostBoundTreeSearch({"env": env})]).plan(1)


@pytest.mark.xfail(
    strict=True,
    reason="BehaviorSpaceLTL.check accepts timeout/memorylimit and ignores both; nothing "
    "in the search consults a clock, so limits must be enforced out of process.",
)
def test_solver_timeout_is_enforced():
    # A solvable env, so the only way this test can fail is the timeout being ignored.
    env = GraphEnv()
    planner = ForbiddenBehaviorLTLPlanner(env, [CostBoundTreeSearch({"env": env})])
    planner.solver_timeout = 0

    with pytest.raises(TimeoutError):
        planner.plan(1)
