"""The UP engine up-lab runs, and the scoring stage, on a Planiverse puzznic problem."""
import pytest

pytest.importorskip('up_lab_worker', reason="the engine implements up-lab-worker's plan-set mixin")
pytest.importorskip('planiverse.up', reason='the engine plans for planiverse.up problems')

from planiverse.planners.width.result import Budget  # noqa: E402
from planiverse.up import problem  # noqa: E402
from unified_planning.engines.results import PlanGenerationResultStatus as Status  # noqa: E402
from unified_planning.exceptions import UPUsageError  # noqa: E402
from unified_planning.shortcuts import PlanValidator  # noqa: E402
from up_lab_worker.stage import PlanEntry, StageRun  # noqa: E402

from behaviour_planning_ltl import BCoveragePlanner, BehaviourSpace, Indicators  # noqa: E402
from behaviour_planning_ltl.up_engine import BehaviourPlannerSim, replay, score  # noqa: E402

FEATURES = [('go', {'events': ['cleared(box-1', 'cleared(box-2']}),
            ('ru', {'pattern': r'^[a-z]+', 'resources': ['left', 'right', 'up', 'down']}), 'cost']
METRICS = {'outcome', 'features', 'behaviours', 'expansions', 'simulator_expansions',
           'optimal_length', 'cost_bound'}


@pytest.mark.parametrize('indicator', ['topk', 'coverage', 'maxsum', 'pool-coverage', 'pool-maxsum'])
def test_every_indicator_returns_valid_plans(indicator):
    task, found = problem('puzznic', index=0), []
    result = BehaviourPlannerSim(indicator, FEATURES).get_plan_set(task, 5, quality_bound=1.5,
                                                                   on_plan=found.append)
    assert result.status == Status.SOLVED_SATISFICING and len(result.plans) == 5
    assert [str(p) for p in found] == [str(p) for p in result.plans]   # reported as found
    assert len({str(p) for p in result.plans}) == 5
    for plan in result.plans:
        with PlanValidator(problem_kind=task.kind, plan_kind=plan.kind) as validator:
            assert validator.validate(task, plan).status.name == 'VALID'
    assert METRICS <= set(result.metrics) and result.metrics['cost_bound'] == '15'
    assert result.metrics['features'] == ('' if indicator == 'topk' else 'go,ru,cost')
    assert result.metrics['behaviours'] == {'topk': '1', 'coverage': '5', 'maxsum': '5'}.get(indicator, '3')
    assert ('pool' in result.metrics) == indicator.startswith('pool')


def test_fewer_plans_than_asked_is_the_complete_set():
    result = BehaviourPlannerSim('topk').get_plan_set(problem('puzznic', index=0), 5)
    assert result.complete is True and len(result.plans) == 1
    assert result.metrics['outcome'] == 'exhausted'


def test_usage_errors():
    with pytest.raises(UPUsageError):
        BehaviourPlannerSim('entropy')
    with pytest.raises(UPUsageError):
        BehaviourPlannerSim(reference='astar')
    with pytest.raises(UPUsageError):
        BehaviourPlannerSim().get_plan_set(problem('puzznic', index=0), None)


def test_score_is_indicators_on_the_valid_distinct_plans(tmp_path):
    task = problem('puzznic', index=0)
    space = BehaviourSpace(task.env, FEATURES, quality_bound=1.5)
    plans = BCoveragePlanner(BehaviourSpace(task.env, [], quality_bound=1.5)).plan(6).plans
    up_plans = [task.plan(p.actions) for p in plans]
    entries = [PlanEntry(i + 1, tmp_path, p, True, len(p.actions), None) for i, p in enumerate(up_plans)]
    entries[1] = PlanEntry(2, tmp_path, up_plans[1], False, None, None)       # invalid
    entries[2] = PlanEntry(3, tmp_path, up_plans[0], True, 10, 1)             # duplicate
    run = StageRun('behaviour-spaces', {'features': FEATURES, 'quality_bound': 1.5}, {}, tmp_path,
                   task, entries)
    result = score(run)

    assert space.prepare(Budget().start()) is None
    scored = [replay(space, plans[i].actions) for i in (0, 3, 4, 5)]
    indicators = Indicators(space)
    assert result.run == {'dimensions': 'go;ru;cost', 'plans': 4,
                          'b_coverage': indicators.b_coverage(scored),
                          'b_maxsum': indicators.b_maxsum(scored),
                          'b_maxmin': indicators.b_maxmin(scored),
                          'b_novelty': indicators.b_novelty(scored, kappa=3)}
    assert sorted(result.plans) == [1, 4, 5, 6]
    assert result.plans[1] == {'behaviour': space.formula(scored[0].behaviour)}


def test_replay_gives_the_planners_behaviours():
    space = BehaviourSpace(problem('puzznic', index=0).env, FEATURES, quality_bound=1.5)
    for plan in BCoveragePlanner(space).plan(5):
        assert replay(space, plan.actions).behaviour == plan.behaviour
        assert replay(space, plan.actions).behaviour_str == plan.behaviour_str
