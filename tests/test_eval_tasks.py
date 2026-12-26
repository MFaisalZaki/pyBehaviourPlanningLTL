"""eval/make_tasks.py: the events it reads off an initial state, and the tasks it wrote."""
import importlib.util
from pathlib import Path

import pytest
import yaml
from planiverse.environments import make
from planiverse.planners.blind import BreadthFirstSearch

from behaviour_planning_ltl.features import make_feature

EVAL = Path(__file__).resolve().parent.parent / 'eval'
spec = importlib.util.spec_from_file_location('make_tasks', EVAL / 'make_tasks.py')
make_tasks = importlib.util.module_from_spec(spec)
spec.loader.exec_module(make_tasks)
ALL_TASKS = yaml.safe_load((EVAL / 'tasks.yaml').read_text())['tasks']
TASKS = [t for t in ALL_TASKS if make_tasks.group(t) == 'games']


@pytest.mark.parametrize('game, literals, expected', [
    ('puzznic', ['at(box-2, 1, 1)', 'at(box-1, 2, 1)', 'at(box-1, 3, 1)', 'at(cursor, 0, 0)'],
     ['cleared(box-1,', 'cleared(box-2,', 'all-boxes-matched(box-1)', 'all-boxes-matched(box-2)']),
    ('lolo', ['at(heart, 10, 0)', 'at(heart, 2, 6)', 'at(lolo, 0, 3)'],
     ['at(lolo, 2, 6)', 'at(lolo, 10, 0)', 'at(egg,']),
    ('flipull', ['at(block-1, 2, 4)', 'at(block-3, 2, 5)', 'holding(block-1)'],
     ['holding(block-1)', 'holding(block-3)', 'at(player, 4)', 'at(player, 2)']),
    # Arms 3 (0011) turn to 6 and 9; arms 5 (0101) to 10 either way.
    ('amazing_tater', ['turnstile(2, 4, 3)', 'turnstile(2, 9, 5)', 'at(block, 5, 6)', 'at(tater1, 1, 1)'],
     ['turnstile(2, 4, 6)', 'turnstile(2, 4, 9)', 'turnstile(2, 9, 10)', 'at(tater1, 5, 6)']),
])
def test_events_come_from_the_initial_state(game, literals, expected):
    assert make_tasks.events(game, literals) == expected


def test_events_are_capped():
    hearts = [f'at(heart, {i}, 0)' for i in range(9)]
    assert len(make_tasks.events('lolo', hearts)) == make_tasks.MAX_EVENTS
    assert make_tasks.events('lolo', hearts)[-1] == 'at(egg,'


def test_the_tasks_are_what_the_script_derives():
    assert len({(t['domain'], t['problem']) for t in ALL_TASKS}) == len(ALL_TASKS)
    assert {t['domain'] for t in TASKS} == set(make_tasks.GAMES)
    for task in TASKS:
        args = dict(task['factory_args'])
        if 'seed' in args:      # drawing one takes seconds: a few of them stand for the rest
            assert task['reference_cost'] >= make_tasks.MIN_LENGTH
            if args['seed'] % 40:
                continue
        game = args.pop('env')
        state, _ = make(game, **args).reset()
        assert task['attributes']['features'] == make_tasks.features(game, state.literals)


def test_nasim_events_follow_the_attack():
    pytest.importorskip('nasim', reason='the simulator of network_attack')
    env = make(make_tasks.NASIM, index=0)
    state, _ = env.reset()
    (_, events), (_, attacks) = make_tasks.nasim_features(env, state)
    assert events['events'] == ['compromised_host_1', 'compromised_host_2', 'at(0,5,1.0)']
    assert {'service = ssh', 'process = tomcat'} <= set(attacks['resources'])
    trace = env.simulate(BreadthFirstSearch().solve(env).plan)
    # None holds at the start, and rooting the sensitive hosts is the goal.
    assert not any(e in state.literals for e in events['events'])
    assert all(e in trace[-1].literals for e in events['events']) and env.is_goal(trace[-1])


def test_the_nasim_pin_is_the_same_in_both_files():
    pin = next(line for line in (EVAL / 'planiverse-overrides.txt').read_text().splitlines()
               if line.startswith('nasim @'))
    assert f'"{pin}"' in (EVAL / 'experiment.yaml').read_text()


def test_pddlgym_tasks_have_usable_features():
    tasks = [t for t in ALL_TASKS if t['domain'].startswith('pddlgym_')]
    assert tasks
    for task in tasks:
        assert task['factory'] == 'pddlgym_tasks:problem' and task['reference_cost'] >= make_tasks.MIN_PDDLGYM
        for spec in task['attributes']['features']:
            make_feature(spec)     # raises on clashing names
