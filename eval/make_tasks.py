#!/usr/bin/env python3
"""Write tasks.yaml: every bundled level of the four pure-Python games that breadth-first
search solves within a CPU limit, then levels from Planiverse's generators until each game has
100, the networks of its NASim environment that search solves, and problems of PDDLGym's environments; each with a behaviour space read off its initial
state, or its goal.

    eval/.venv/bin/python eval/make_tasks.py                  # 10 s per level
    eval/.venv/bin/python eval/make_tasks.py --time 300       # keeps harder levels too
    eval/.venv/bin/python eval/make_tasks.py --only pddlgym   # leaves the other tasks as they are

A generated level is the first seeds' that is distinct, needs at least MIN_LENGTH actions
(many draws are trivial) and is drawn and solved in SEED_TIME: every run draws it again. Of a
PDDLGym domain the PER_DOMAIN problems with the longest shortest plans are kept, among those of
its first CANDIDATES problems and test problems that breadth-first search solves.

The behaviour space is a rule per game (see `events`), not a choice per level: no plan is
looked at. eval/setup.sh installs what this needs.
"""
import argparse
import json
import os
import re
import resource
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
GAMES = ('puzznic', 'lolo', 'flipull', 'amazing_tater')
NASIM = 'network_attack'
LEVELS = 100         # what Planiverse bundles of each
PER_GAME = 100       # generated levels fill each game up to this many
SEEDS = 600          # at most this many seeds are tried for a game
SEED_TIME = 5        # CPU seconds to draw and solve a generated level
MIN_LENGTH = 15      # the shortest plan of a generated level
MAX_EVENTS = 6       # `go` has a property per ordered pair of events: 36 for 6
# One variant of each PDDLGym domain that is deterministic and that PDDLGym runs without Prolog.
PDDLGYM = ('baking', 'blocks_operator_actions', 'conditionalblocks', 'conditionalferry', 'depot', 'doors',
           'elevator', 'footwear', 'generated_blocks', 'gripper', 'hanoi_operator_actions', 'hiking',
           'manyferry', 'manygrid', 'manygripper', 'manylogistics', 'manymiconic', 'maze', 'meetpass',
           'minecraft', 'movie', 'newspapers', 'onearmedgripper', 'rearrangement', 'slidetile', 'sokoban',
           'spannerlearning', 'trapnewspapers', 'travel', 'tsp', 'visit_all')
CANDIDATES = 30
PER_DOMAIN = 10
NASIM_RESOURCE = r'^\w+|(?:service|process) = \w+'
MIN_PDDLGYM = 5      # the shortest plan of a PDDLGym problem
DIRECTIONS = ['left', 'right', 'up', 'down']
RESOURCES = {'puzznic': DIRECTIONS, 'lolo': [*DIRECTIONS, 'shoot'],
             'flipull': ['up', 'down', 'throw'], 'amazing_tater': DIRECTIONS}

HEADER = """\
# The tasks: up-lab benchmark manifest of Planiverse's pure-Python games, its NASim networks
# (network_attack) and PDDLGym's environments. Written by eval/make_tasks.py; do not edit, change that script.
#
# {count} tasks: {games}.
# Of a game or network_attack, pNN is a bundled level, kept when breadth-first search solves it in {time} CPU seconds,
# and sNNN is drawn by Planiverse's generator from seed NNN. Of a pddlgym_ domain, pNN is a
# problem of the environment and tNN one of its test environment. The shortest plan length is
# `reference_cost`. `features` is the task's behaviour space, as BehaviourSpace takes it; the
# rules behind the `go` events are in eval/README.md.
tasks:
"""


def events(game, literals):
    """The `go` events of a level, as literal prefixes, from its initial state's literals."""
    literals = sorted(map(str, literals))

    def found(pattern):
        return sorted({tuple(m.groups()) for x in literals if (m := re.fullmatch(pattern, x))},
                      key=lambda groups: [int(g) if g.isdigit() else g for g in groups])

    if game == 'puzznic':      # each colour's first match, and its last block going
        colours = [c for c, in found(r'at\(box-(\w+), .*')]
        names = [f'cleared(box-{c},' for c in colours] + [f'all-boxes-matched(box-{c})' for c in colours]
    elif game == 'lolo':       # standing where each heart was, i.e. collecting it; making an egg
        names = [f'at(lolo, {r}, {c})' for r, c in found(r'at\(heart, (\d+), (\d+)\)')][:MAX_EVENTS - 1]
        names.append('at(egg,')
    elif game == 'flipull':    # each colour coming into hand; climbing to rows 4 and 2
        names = [f'holding(block-{c})' for c, in found(r'at\(block-(\w+), .*')][:MAX_EVENTS - 2]
        names += ['at(player, 4)', 'at(player, 2)']
    elif game == 'amazing_tater':   # each turnstile turned either way; each block's cell entered
        names = []
        for r, c, arms in found(r'turnstile\((\d+), (\d+), (\d+)\)'):
            arms = int(arms)        # a bit per arm; a quarter turn rotates the four bits
            turned = {((arms << k) | (arms >> (4 - k))) & 15 for k in (1, 3)} - {arms}
            names += [f'turnstile({r}, {c}, {x})' for x in sorted(turned)]
        names += [f'at(tater1, {r}, {c})' for r, c in found(r'at\(block, (\d+), (\d+)\)')]
    else:
        raise ValueError(f'no events are defined for {game!r}')
    return names[:MAX_EVENTS]


def features(game, literals):
    names = events(game, literals)
    ru = ['ru', {'pattern': '^[a-z]+', 'resources': RESOURCES[game]}]
    return [['go', {'events': names}], ru] if names else [ru]


def nasim_features(env, state):
    """`go`: the sensitive hosts rooted, then a foothold gained on each other host; `ru`: the
    kinds of action used, and the services and processes attacked."""
    network = env.env.network
    rows = {address: state.host_num_map[address] for address in network.address_space}
    names = [f'compromised_host_{rows[a]}' for a in network.sensitive_addresses]
    foothold = type(state.get_host(network.address_space[0]))._compromised_idx
    names += [f'at({row},{foothold},1.0)' for a, row in rows.items() if a not in network.sensitive_addresses]
    used = {m for a in env.actionslist for m in re.findall(NASIM_RESOURCE, str(a)) if not m.endswith('= None')}
    kinds = {'Exploit', 'PrivilegeEscalation', 'SubnetScan'}       # the ones that change the state
    resources = sorted(kinds) + sorted(m for m in used if '=' in m)
    return [['go', {'events': names[:MAX_EVENTS]}], ['ru', {'pattern': NASIM_RESOURCE, 'resources': resources}]]


def pddlgym_features(simulator, state):
    """`go`: the order in which the goal's facts are achieved, of those not true at the start;
    `ru`: the operators used."""
    names = [fact for fact in simulator.goals if fact not in state.literals][:MAX_EVENTS]
    ru = ['ru', {'pattern': r'^[^(]+', 'resources': simulator.operators}]
    return [['go', {'events': names}], ru] if names else [ru]


def solve(game, source, number, seconds):
    """In a process of its own: prints the level's shortest length, initial state and features."""
    resource.setrlimit(resource.RLIMIT_CPU, (seconds, seconds + 1))
    from planiverse.environments import make
    from planiverse.planners.blind import BreadthFirstSearch

    if source == 'index' and game.startswith('PDDLEnv'):
        from pddlgym_tasks import PDDLGymSimulator, registry
        if game not in registry or number >= len(PDDLGymSimulator(game).env.problems):
            print(json.dumps({'cost': None}))
            return
        env = PDDLGymSimulator(game, number)
        state, _ = env.reset()
        space = pddlgym_features(env, state)
    else:
        env = make(game, **{source: number})
        state, _ = env.reset()
        space = nasim_features(env, state) if game == NASIM else features(game, state.literals)
    plan = BreadthFirstSearch().solve(env).plan
    print(json.dumps({'cost': len(plan) if plan else None, 'state': sorted(map(str, state.literals)),
                      'features': space}))


def screen(game, source, number, seconds):
    """The level's task, or why it is not one: 'limit' or 'no plan'."""
    done = subprocess.run([sys.executable, __file__, '--level', game, source, str(number), '--time', str(seconds)],
                          capture_output=True, text=True)
    if done.returncode < 0:      # stopped at the CPU limit
        return 'limit'
    if done.returncode:
        if 'GenerationError' in done.stderr:     # the generator gave this seed up
            return 'no plan'
        raise RuntimeError(f'{game} {source} {number}:\n{done.stderr}')
    result = json.loads(done.stdout)
    if not result['cost']:
        return 'no plan'
    name = f'p{number:02}' if source == 'index' else f's{number:03}'
    return {'domain': game, 'problem': name, 'format': 'python', 'factory': 'planiverse.up:problem',
            'factory_args': {'env': game, source: number}, 'reference_cost': result['cost'],
            'attributes': {'features': result['features']}}, result['state']


def bundled(pool, seconds, names):
    levels = [(game, 'index', index, seconds) for game in names for index in range(LEVELS)]
    results = list(pool.map(lambda level: screen(*level), levels))
    outcomes = Counter((level[0], r if isinstance(r, str) else 'solved') for level, r in zip(levels, results))
    for (game, outcome), n in sorted(outcomes.items()):
        print(f'{game:15}{outcome:10}{n}')
    return [r[0] for r in results if not isinstance(r, str)]


def generated(pool, game, wanted):
    """The first `wanted` levels, in seed order, that qualify."""
    kept, seen, tried = [], set(), 0
    while len(kept) < wanted and tried < SEEDS:
        batch = range(tried, min(tried + 40, SEEDS))
        tried = batch.stop
        for r in pool.map(lambda seed: screen(game, 'seed', seed, SEED_TIME), batch):
            if isinstance(r, str) or r[0]['reference_cost'] < MIN_LENGTH or tuple(r[1]) in seen:
                continue
            seen.add(tuple(r[1]))
            kept.append(r[0])
    print(f'{game:15}{len(kept[:wanted])} generated, {tried} seeds tried', flush=True)
    return kept[:wanted]


def pddlgym(pool, seconds):
    """Of each domain, the PER_DOMAIN problems with the longest shortest plans."""
    # Past an environment's last problem the answer is 'no plan'.
    levels = [(domain, test, number) for domain in PDDLGYM for test in (False, True) for number in range(CANDIDATES)]
    names = {(d, t): f'PDDLEnv{d.capitalize()}{"Test" if t else ""}-v0' for d in PDDLGYM for t in (False, True)}
    results = dict(zip(levels, pool.map(
        lambda level: screen(names[level[:2]], 'index', level[2], seconds), levels)))
    tasks = []
    for domain in PDDLGYM:
        found, seen = [], set()
        for level in [x for x in levels if x[0] == domain]:
            result = results[level]
            if isinstance(result, str) or result[0]['reference_cost'] < MIN_PDDLGYM:
                continue
            task, state = result
            key = (tuple(state), json.dumps(task['attributes']))    # the initial state and the goal
            if key not in seen:
                seen.add(key)
                found.append({**task, 'domain': f'pddlgym_{domain}', 'factory': 'pddlgym_tasks:problem',
                              'problem': f'{"t" if level[1] else "p"}{level[2]:02}'})
        kept = sorted(found, key=lambda t: -t['reference_cost'])[:PER_DOMAIN]
        limit = sum(r == 'limit' for level, r in results.items() if level[0] == domain)
        print(f'{domain:25}{len(kept):3} kept of {len(found):3}, {limit} at the limit', flush=True)
        tasks += sorted(kept, key=lambda t: t['problem'])
    return tasks


def games(pool, seconds):
    levels = bundled(pool, seconds, GAMES)
    tasks = []
    for game in GAMES:
        own = [t for t in levels if t['domain'] == game]
        tasks += own + generated(pool, game, PER_GAME - len(own))
    return tasks


def group(task):
    """What `--only` calls the task's part of tasks.yaml."""
    domain = task['domain']
    return 'pddlgym' if domain.startswith('pddlgym_') else 'nasim' if domain == NASIM else 'games'


def read(path, part):
    """The tasks of one part of a tasks.yaml already written."""
    import yaml
    return [t for t in yaml.safe_load(path.read_text())['tasks'] if group(t) == part]


def write(path, tasks, seconds):
    kinds = Counter((t['domain'], 'seed' in t['factory_args']) for t in tasks)
    counts = ',\n# '.join(f'{g} {kinds[g, False]} bundled and {kinds[g, True]} generated' for g in GAMES)
    counts += f',\n# {NASIM} {kinds[NASIM, False]}'
    gym = [t['domain'] for t in tasks if t['domain'].startswith('pddlgym_')]
    counts += f', PDDLGym {len(gym)} of {len(set(gym))} domains'
    lines = [f'  - {{domain: {t["domain"]}, problem: "{t["problem"]}", format: python, factory: "{t["factory"]}",\n'
             f'     factory_args: {json.dumps(t["factory_args"])}, reference_cost: {t["reference_cost"]},\n'
             f'     attributes: {{features: {json.dumps(t["attributes"]["features"])}}}}}\n' for t in tasks]
    path.write_text(HEADER.format(time=seconds, count=len(tasks), games=counts) + ''.join(lines))
    print(f'{len(tasks)} tasks in {path}')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--time', type=int, default=10,
                        help='CPU seconds per bundled level or PDDLGym problem (default: 10)')
    parser.add_argument('--only', choices=['games', 'nasim', 'pddlgym'], help='keep the other tasks of the output file')
    parser.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) - 4))
    parser.add_argument('--output', type=Path, default=HERE / 'tasks.yaml')
    parser.add_argument('--level', nargs=3, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.level:
        solve(args.level[0], args.level[1], int(args.level[2]), args.time)
        return
    with ThreadPoolExecutor(args.workers) as pool:
        parts = {'games': games, 'nasim': lambda *to: bundled(*to, [NASIM]), 'pddlgym': pddlgym}
        tasks = [task for part, make_part in parts.items()
                 for task in (make_part(pool, args.time) if args.only in (None, part) else read(args.output, part))]
    write(args.output, tasks, args.time)


if __name__ == '__main__':
    main()
