import re
import time

import pytest

from conftest import ALL_FEATURES, FEATURES, DeliveryEnv, behaviour_of, enumerate_plans, prepared_space
from behaviour_planning_ltl import BCoveragePlanner, BehaviourSpace, BMaxSumPlanner, Indicators


def cheapest_per_behaviour(space):
    plans, _ = enumerate_plans(space)
    cheapest = {}
    for actions, partials in plans.items():
        b = behaviour_of(space, partials)
        cheapest[b] = min(cheapest.get(b, len(actions)), len(actions))
    return cheapest, plans


def check_valid(space, plan):
    trace = space.env.simulate(plan.actions)
    assert space.env.is_goal(trace[-1]) and not any(space.env.is_goal(s) for s in trace[:-1])
    assert [s.literals for s in trace] == [s.literals for s in plan.states]
    assert plan.cost <= space.cost_bound


@pytest.mark.parametrize('features', [FEATURES, ALL_FEATURES])
def test_b_coverage_finds_every_behaviour_with_a_cheapest_plan(features):
    space = prepared_space(features)
    cheapest, _ = cheapest_per_behaviour(space)
    result = BCoveragePlanner(space).plan(len(cheapest))
    assert result.status == 'complete'
    assert {p.behaviour: p.cost for p in result} == cheapest
    for plan in result:
        check_valid(space, plan)


def test_early_pruning_expands_fewer_nodes():
    k = len(cheapest_per_behaviour(prepared_space(FEATURES))[0])
    pruned = BCoveragePlanner(BehaviourSpace(DeliveryEnv(), FEATURES, quality_bound=2.0)).plan(k)
    blind = BehaviourSpace(DeliveryEnv(), FEATURES, quality_bound=2.0)
    for f in blind.features:
        f.reach, f.bound = (lambda partial: None), (lambda partial, v: 1.0)
    unpruned = BCoveragePlanner(blind).plan(k)
    assert {p.behaviour for p in pruned} == {p.behaviour for p in unpruned}
    assert pruned.expansions < unpruned.expansions


@pytest.mark.parametrize('features, quality_bound', [(FEATURES, 2.0), (ALL_FEATURES, 1.5)])
def test_b_maxsum_takes_the_best_marginal_gain_at_every_step(features, quality_bound):
    space = prepared_space(features, quality_bound)
    cheapest, _ = cheapest_per_behaviour(space)
    result = BMaxSumPlanner(space).plan(len(cheapest))
    gains = [float(g) for g in re.findall(r'gain ([\d.e-]+)\.', '\n'.join(result.logs))]
    assert len(gains) == len(result) == len(cheapest)
    indicators = Indicators(space)
    assert result.plans[0].cost == space.shortest
    for i, plan in enumerate(result.plans):
        held = [p.behaviour for p in result.plans[:i]]
        options = {b: sum(space.psi(b, h) for h in held) for b in cheapest if b not in held}
        best = max(options.values())
        assert gains[i] == pytest.approx(best)
        assert options[plan.behaviour] == pytest.approx(best)
        assert plan.cost == min(cheapest[b] for b, g in options.items() if g == pytest.approx(best))
        before = indicators.b_maxsum(result.plans[:i])
        assert indicators.b_maxsum(result.plans[:i + 1]) - before == pytest.approx(gains[i])
        check_valid(space, plan)


@pytest.mark.parametrize('planner', [BCoveragePlanner, BMaxSumPlanner])
def test_fill_adds_distinct_plans_round_robin(planner):
    space = prepared_space(FEATURES, 1.5)
    cheapest, plans = cheapest_per_behaviour(space)
    result = planner(space).plan(len(plans) + 5)
    assert result.status == 'exhausted' and len(result) == len(plans)
    assert len({tuple(p.actions) for p in result}) == len(plans)
    for plan in result:
        check_valid(space, plan)
        assert plan.behaviour == behaviour_of(space, plans[tuple(plan.actions)])
    first_round = result.plans[len(cheapest):][:sum(
        1 for b in cheapest if sum(behaviour_of(space, p) == b for p in plans.values()) > 1)]
    assert len({p.behaviour for p in first_round}) == len(first_round)


def test_no_features_gives_top_k():
    space = BehaviourSpace(DeliveryEnv(), [], quality_bound=1.5)
    result = BCoveragePlanner(space).plan(4)
    assert result.status == 'complete' and len({tuple(p.actions) for p in result}) == 4
    assert result.plans[0].cost == space.shortest
    assert {p.behaviour_str for p in result} == {'true'}


@pytest.mark.parametrize('planner', [BCoveragePlanner, BMaxSumPlanner])
def test_timeout_returns_the_plans_found_so_far(planner):
    space = prepared_space(FEATURES)
    result = planner(space).plan(10, timeout=0.2, on_plan=lambda plan: time.sleep(0.3))
    assert result.status == 'timeout' and len(result) == 1


def test_unsolvable():
    result = BMaxSumPlanner(BehaviourSpace(DeliveryEnv(goal_parcels=['pX']), FEATURES)).plan(3)
    assert result.status == 'unsolvable' and not result.plans


@pytest.mark.parametrize('planner', [BCoveragePlanner, BMaxSumPlanner])
def test_width_mode_is_incomplete_and_says_so(planner):
    from planiverse.planners.width import IW
    env = DeliveryEnv(goal_parcels=['pA'])
    assert IW(width=1).solve(env).solved
    full = planner(BehaviourSpace(env, FEATURES, quality_bound=2.0)).plan(200)
    space = BehaviourSpace(env, FEATURES, quality_bound=2.0, width=1)
    result = planner(space).plan(200)
    assert result.status == 'exhausted' and 0 < len(result) < len(full)
    assert {p.behaviour for p in result} < {p.behaviour for p in full}
    assert result.expansions < full.expansions
    assert any('incomplete' in line for line in result.logs)
    for plan in result:
        check_valid(space, plan)
