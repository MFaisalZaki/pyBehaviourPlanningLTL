"""The one bug left standing in the DEFAULT configuration: the IW novelty rule.

Fixing it in place would change which plans the planner finds and therefore the
published results, so the default keeps the inverted rule and the fix lives behind
flags: SearchConfiguration(novelty_rule='classic') corrects the test inside IW, and
SearchConfiguration(search='bfws') sidesteps it entirely (novelty orders, never filters).
See docs/05-troubleshooting.md#cause-the-iw-novelty-rule-is-inverted.

The xfail asserts the behaviour the DEFAULT planner *should* have. It is strict, so if
the default rule is ever changed this test turns into a failure and forces the decision
to be recorded here. The tests after it pin that both flagged fixes actually work, and
that the corrected rule is monotone in i — wider i admits more, not less.
"""

import pytest

from behaviour_planning_ltl.bss.features.cost_bound import CostBoundTreeSearch
from behaviour_planning_ltl.bss.search_configuration import SearchConfiguration
from behaviour_planning_ltl.fbi.planner import ForbiddenBehaviorLTLPlanner

from conftest import RevisitEnv, bfs_reaches_goal

REVISIT_PLAN = ["move(hall)", "move(key_room)", "move(hall)", "move(door)"]


def test_revisit_problem_is_genuinely_solvable():
    """Guards the xfail below: the plan exists, so failing to find it is the search's fault
    and not a broken fixture."""
    actions = bfs_reaches_goal(RevisitEnv())

    assert [str(a) for a in actions] == REVISIT_PLAN


@pytest.mark.xfail(
    strict=True,
    reason="The IW novelty rule (iw_planner.py, legacy branch) prunes successors adding "
    "fewer than i new literals, so a step back to an already-seen state is never allowed "
    "and a larger i searches less rather than more. The DEFAULT planner reports no plans. "
    "Same root cause as PDDLEnvGripper-v0. Fixed behind flags — "
    "SearchConfiguration(novelty_rule='classic') or SearchConfiguration(search='bfws') — "
    "which the tests below pin; the default deliberately preserves the published results.",
)
def test_finds_a_plan_that_must_revisit_a_state():
    env = RevisitEnv()

    plans = ForbiddenBehaviorLTLPlanner(env, [CostBoundTreeSearch({"env": env})]).plan(1)

    assert len(plans) == 1


def revisit_plans(config):
    env = RevisitEnv()
    return ForbiddenBehaviorLTLPlanner(env, [CostBoundTreeSearch({"env": env})], config=config).plan(1)


def test_classic_novelty_finds_the_plan_that_must_revisit_a_state():
    plans = revisit_plans(SearchConfiguration(novelty_rule="classic"))

    assert len(plans) == 1
    assert [str(a) for a in next(iter(plans)).actions] == REVISIT_PLAN


def test_bfws_finds_the_plan_that_must_revisit_a_state():
    plans = revisit_plans(SearchConfiguration(search="bfws"))

    assert len(plans) == 1
    assert [str(a) for a in next(iter(plans)).actions] == REVISIT_PLAN


def test_classic_novelty_is_monotone_in_i():
    """search() iterates i upward expecting each round to widen. Under the corrected
    rule it does: the revisit step fails 1-novelty (both atoms already seen) but the
    pair (at_hall, has_key) is new, so i=1 finds nothing and i=2 finds the plan —
    the solver records the width that succeeded."""
    env = RevisitEnv()
    planner = ForbiddenBehaviorLTLPlanner(
        env, [CostBoundTreeSearch({"env": env})],
        config=SearchConfiguration(novelty_rule="classic"),
    )
    plans = planner.plan(1)

    assert len(plans) == 1
    assert planner.behaviour_space.solver.i == 2, "i=1 correctly found nothing; i=2 widened"


def test_classic_novelty_unit_semantics():
    """Novelty 1 = an unseen atom; novelty 2 = an unseen pair; admitting a state
    records its tuples. The published rule has no such monotone reading."""
    from behaviour_planning_ltl.bss.tree_search_planners.iw_planner import IWPlanner

    planner = IWPlanner(env=None, upperbound=10, factor_state=None)
    novel = planner.__is_novel_classic__

    seen = set()
    assert novel(frozenset({"a", "b"}), 1, seen), "first sight of a and b"
    assert not novel(frozenset({"a"}), 1, seen), "a alone adds no new atom"
    assert not novel(frozenset({"a", "b"}), 1, seen), "no new atom either"

    seen2 = set()
    assert novel(frozenset({"a"}), 2, seen2)
    assert novel(frozenset({"b"}), 2, seen2)
    assert novel(frozenset({"a", "b"}), 2, seen2), "the pair (a, b) is new at width 2"
    assert not novel(frozenset({"a", "b"}), 2, seen2)
