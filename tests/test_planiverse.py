import pytest

pytest.importorskip('planiverse.environments')
from planiverse.environments import make  # noqa: E402

from behaviour_planning_ltl import BCoveragePlanner, BehaviourSpace, BMaxSumPlanner, Indicators  # noqa: E402

FEATURES = [('go', {'events': ['cleared(box-1', 'cleared(box-2']}),
            ('ru', {'pattern': r'^[a-z]+', 'resources': ['left', 'right', 'up', 'down']})]


@pytest.mark.parametrize('planner', [BCoveragePlanner, BMaxSumPlanner])
def test_puzznic(planner):
    env = make('puzznic', index=0)
    space = BehaviourSpace(env, FEATURES, quality_bound=1.2)
    result = planner(space).plan(5)
    assert result.status == 'complete' and result.optimal_length == 10
    assert len({tuple(p.actions) for p in result}) == 5
    assert len({p.behaviour for p in result}) == 3
    for plan in result:
        assert env.validate(plan.actions) and plan.cost <= 12
    assert Indicators(space).b_coverage(result.plans) == 3
