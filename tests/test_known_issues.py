"""The one bug left standing: the IW novelty rule.

Fixing it in place would change which plans the planner finds and therefore the
published results, so the *default* configuration keeps the inverted rule and the
xfail below keeps pinning it. The corrected rule now exists behind
``SearchConfig(novelty_rule='standard')`` (and BFWS sidesteps the filter entirely
with ``SearchConfig(search='bfws')``); the companion tests here record that the
flagged configurations solve exactly the case the default cannot. See
docs/05-troubleshooting.md#cause-the-iw-novelty-rule-is-inverted and
docs/06-search-configuration.md.

The xfail asserts the behaviour the *default* planner should have. It is strict,
so if the default rule is ever changed this test turns into a failure and forces
the decision to be recorded here.
"""

import pytest

from behaviour_planning_ltl.bss.features.cost_bound import CostBoundTreeSearch
from behaviour_planning_ltl.bss.search_config import SearchConfig
from behaviour_planning_ltl.fbi.planner import ForbiddenBehaviorLTLPlanner

from conftest import RevisitEnv, bfs_reaches_goal


def test_revisit_problem_is_genuinely_solvable():
    """Guards the xfail below: the plan exists, so failing to find it is the search's fault
    and not a broken fixture."""
    actions = bfs_reaches_goal(RevisitEnv())

    assert [str(a) for a in actions] == ["move(hall)", "move(key_room)", "move(hall)", "move(door)"]


@pytest.mark.xfail(
    strict=True,
    reason="The default configuration keeps the published IW novelty rule "
    "(iw_planner.py), which prunes successors adding fewer than i new literals, "
    "so a step back to an already-seen state is never allowed and a larger i "
    "searches less rather than more. The planner reports no plans. Same root "
    "cause as PDDLEnvGripper-v0 (whose four-ball conjunctive goal additionally "
    "exceeds any practical width, so it needs search='bfws'). This case is "
    "fixed behind SearchConfig(novelty_rule='standard') and by "
    "SearchConfig(search='bfws') — see the tests below.",
)
def test_finds_a_plan_that_must_revisit_a_state():
    env = RevisitEnv()

    plans = ForbiddenBehaviorLTLPlanner(env, [CostBoundTreeSearch({"env": env})]).plan(1)

    assert len(plans) == 1


def test_the_standard_novelty_flag_fixes_the_revisit_case():
    """The recorded decision: same problem, corrected rule, plan found (at width 2 —
    the revisit adds no new literal but does add a new literal *pair*)."""
    env = RevisitEnv()

    planner = ForbiddenBehaviorLTLPlanner(env, [CostBoundTreeSearch({"env": env})],
                                          config=SearchConfig(novelty_rule="standard"))

    assert len(planner.plan(1)) == 1


def test_bfws_sidesteps_the_novelty_filter_entirely():
    """BFWS keeps non-novel states (sorted last) instead of discarding them, so the
    revisit survives without any width iteration."""
    env = RevisitEnv()

    planner = ForbiddenBehaviorLTLPlanner(env, [CostBoundTreeSearch({"env": env})],
                                          config=SearchConfig(search="bfws"))

    assert len(planner.plan(1)) == 1
