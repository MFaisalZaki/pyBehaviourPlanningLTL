"""eval/pddlgym_tasks.py: PDDLGym behind the simulator interface."""
import sys
from pathlib import Path

import pytest

pytest.importorskip('pddlgym', reason='the simulator of the pddlgym tasks')
pytest.importorskip('planiverse.up', reason='the tasks are planiverse.up problems')
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'eval'))

from make_tasks import pddlgym_features  # noqa: E402
from pddlgym_tasks import PDDLGymSimulator, problem  # noqa: E402
from planiverse.planners.blind import BreadthFirstSearch  # noqa: E402
from unified_planning.shortcuts import PlanValidator  # noqa: E402

from behaviour_planning_ltl import BCoveragePlanner, BehaviourSpace  # noqa: E402

BLOCKS = 'PDDLEnvBlocks_operator_actions-v0'


@pytest.mark.parametrize('env', [BLOCKS, 'PDDLEnvSokoban-v0', 'PDDLEnvHiking-v0'])
def test_search_and_replay_agree_with_pddlgym(env):
    simulator = PDDLGymSimulator(env)
    plan = BreadthFirstSearch().solve(simulator).plan
    trace = simulator.simulate(plan)
    assert len(trace) == len(plan) + 1 and simulator.is_goal(trace[-1])
    assert not any(simulator.is_goal(state) for state in trace[:-1])
    # The same actions through PDDLGym's own step.
    simulator.reset()
    for action, state in zip(plan, trace[1:]):
        named = {str(a): a for a in simulator.env.action_space.all_ground_literals(simulator.env.get_state())}
        raw, _, done, _, _ = simulator.env.step(named[action])
        assert frozenset(map(str, raw.literals)) == state.literals
    assert done


def test_expanding_a_state_does_not_depend_on_what_was_expanded_before():
    simulator = PDDLGymSimulator(BLOCKS)
    start, _ = simulator.reset()
    first = simulator.successors(start)
    for _, child in first:
        simulator.successors(child)
    assert simulator.successors(start) == first
    assert all(child != start for _, child in first)


def test_plans_are_valid_up_plans_with_goal_order_behaviours():
    task = problem(BLOCKS)
    state, _ = task.env.reset()
    space = BehaviourSpace(task.env, pddlgym_features(task.env, state))
    plans = BCoveragePlanner(space).plan(5).plans
    assert plans
    for plan in plans:
        up_plan = task.plan(plan.actions)
        fresh = problem(BLOCKS)
        with PlanValidator(problem_kind=fresh.kind, plan_kind=up_plan.kind) as validator:
            assert validator.validate(fresh, fresh.plan(plan.actions)).status.name == 'VALID'
