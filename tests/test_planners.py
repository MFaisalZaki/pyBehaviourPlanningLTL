"""Theorems 1 to 3 of docs/soundness.md inside the planners, and what every result promises,
against brute-force enumeration on random simulators."""
import re
import time

import pytest
from flloat.parser.ltlf import LTLfParser
from hypothesis import assume, given
from hypothesis import strategies as st

from behaviour_planning_ltl import BCoveragePlanner, BehaviourSpace, BMaxSumPlanner, Indicators
from conftest import GraphEnv, State, build_world, simulators, trace_of, worlds

parse = LTLfParser()


def fresh(world, **options):
    space = world.space
    return BehaviourSpace(space.env, space.features, quality_bound=space.quality_bound, **options)


def watch(space):
    """Record every node `covered` accepts, with the held set it was judged against."""
    pruned, covered = [], space.covered

    def recording(node, held):
        if covered(node, held):
            pruned.append((node.key, frozenset(held)))
            return True
        return False

    space.covered = recording
    return pruned


def check_plan(world, space, plan):
    env, trace = space.env, space.env.simulate(plan.actions)
    assert env.is_goal(trace[-1])
    assert not any(env.is_goal(s) or env.is_terminal(s) for s in trace[:-1])
    assert [s.literals for s in trace] == [s.literals for s in plan.states]
    assert plan.cost <= space.cost_bound and tuple(plan.actions) in world.plans
    assert plan.behaviour == world.behaviour(tuple(plan.actions))
    assert parse(plan.behaviour_str).truth(trace_of(space, plan.actions), 0)


@given(worlds(), st.sampled_from([None, 1]))
def test_theorem1_planners_prune_only_nodes_that_complete_to_held_behaviours(world, width):
    by_key = {}
    for prefix, node in world.prefixes.items():
        by_key.setdefault(node.key, []).append(prefix)
    for planner in (BCoveragePlanner, BMaxSumPlanner):
        space = fresh(world, width=width)
        pruned = watch(space)
        result = planner(space).plan(len(world.behaviours))
        assert {p.behaviour for p in result} <= world.behaviours
        for key, held in pruned:
            assert key in by_key
            for prefix in by_key[key]:
                assert world.reachable(prefix) <= held


@given(worlds(), st.data())
def test_theorem2_corollary2_b_coverage_returns_every_behaviour_with_a_shortest_plan(world, data):
    cheapest = world.cheapest()
    assume(len(cheapest) > 1)   # one behaviour is the top-k case, tested below
    result = BCoveragePlanner(fresh(world)).plan(len(cheapest))
    assert result.status == 'complete'
    assert {p.behaviour: p.cost for p in result} == cheapest
    k = data.draw(st.integers(1, len(cheapest)))
    fewer = BCoveragePlanner(fresh(world)).plan(k)
    assert fewer.status == 'complete' and len({p.behaviour for p in fewer}) == k == len(fewer)


@given(worlds())
def test_theorem3_each_b_maxsum_step_takes_the_best_gain(world):
    space, behaviours = fresh(world), world.behaviours
    assume(len(behaviours) > 1)   # with one behaviour there is no gain to compare
    result = BMaxSumPlanner(space).plan(len(behaviours))
    gains = [float(g) for g in re.findall(r'gain ([\d.e-]+)\.', '\n'.join(result.logs))]
    assert len(gains) == len(result) == len(behaviours)
    assert result.plans[0].cost == space.shortest
    indicators = Indicators(space)
    for i, plan in enumerate(result.plans):
        held = [p.behaviour for p in result.plans[:i]]
        best = max(round(sum(space.psi(b, h) for h in held), 9) for b in behaviours if b not in held)
        assert plan.behaviour not in held
        assert gains[i] == best == round(sum(space.psi(plan.behaviour, h) for h in held), 9)
        step = indicators.b_maxsum(result.plans[:i + 1]) - indicators.b_maxsum(result.plans[:i])
        assert step == pytest.approx(gains[i], abs=1e-8)


@given(worlds(), st.integers(0, 4), st.sampled_from([BCoveragePlanner, BMaxSumPlanner]))
def test_returned_plans_are_valid_distinct_and_filled_round_robin(world, extra, planner):
    space = fresh(world)
    behaviours = world.behaviours
    k = len(behaviours) + extra
    result = planner(space).plan(k)
    assert result.status == ('complete' if k <= len(world.plans) else 'exhausted')
    assert len(result) == min(k, len(world.plans))
    assert len({tuple(p.actions) for p in result}) == len(result)
    for plan in result:
        check_plan(world, space, plan)
    trace = {tuple(p.actions): trace_of(space, p.actions) for p in result}
    for plan in result.plans[:len(behaviours)]:
        for other in result.plans[:len(behaviours)]:
            if other.behaviour != plan.behaviour:
                assert not parse(other.behaviour_str).truth(trace[tuple(plan.actions)], 0)
    several = sum(1 for b in behaviours if sum(world.behaviour(a) == b for a in world.plans) > 1)
    first_round = result.plans[len(behaviours):len(behaviours) + several]
    assert len({p.behaviour for p in first_round}) == len(first_round)


@given(simulators(), st.integers(1, 6))
def test_empty_model_gives_top_k(env, k):
    world = build_world(env, [], 2.0)
    if world is None:
        return
    result = BCoveragePlanner(fresh(world)).plan(k)
    assert len(result) == min(k, len(world.plans)) and len({tuple(p.actions) for p in result}) == len(result)
    assert result.plans[0].cost == world.space.shortest
    assert {p.behaviour_str for p in result} == {'true'}


def line_env(goal_reachable=True):
    states = [State(i, frozenset({f'at(s{i})'} | ({'p'} if i == 1 else set()))) for i in range(3)]
    edges = [[('go(x)', 1), ('go(y)', 2)], [('push(x)', 2)], []] if goal_reachable else [[('go(x)', 1)], [], []]
    return GraphEnv(states, edges, {2}, set())


def test_unsolvable():
    result = BMaxSumPlanner(BehaviourSpace(line_env(False), [], quality_bound=2.0)).plan(3)
    assert result.status == 'unsolvable' and not result.plans


@pytest.mark.parametrize('planner', [BCoveragePlanner, BMaxSumPlanner])
def test_timeout_returns_the_plans_found_so_far(planner):
    from behaviour_planning_ltl import go
    space = BehaviourSpace(line_env(), [go(['p'])], quality_bound=2.0)
    result = planner(space).plan(10, timeout=0.2, on_plan=lambda plan: time.sleep(0.3))
    assert result.status == 'timeout' and len(result) == 1
