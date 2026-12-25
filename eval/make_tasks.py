#!/usr/bin/env python3
"""Write tasks.yaml: every bundled level of the four pure-Python games that breadth-first
search solves within a CPU limit, then levels from Planiverse's generators until each game has
100, each with a behaviour space read off its initial state.

    eval/.venv/bin/python eval/make_tasks.py                  # 10 s per level
    eval/.venv/bin/python eval/make_tasks.py --time 300       # keeps harder levels too
    eval/.venv/bin/python eval/make_tasks.py --keep           # only draws the generated levels again

A generated level is the first seeds' that is distinct, needs at least MIN_LENGTH actions
(many draws are trivial) and is drawn and solved in SEED_TIME: every run draws it again.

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
LEVELS = 100         # what Planiverse bundles of each
PER_GAME = 100       # generated levels fill each game up to this many
SEEDS = 600          # at most this many seeds are tried for a game
SEED_TIME = 5        # CPU seconds to draw and solve a generated level
MIN_LENGTH = 15      # the shortest plan of a generated level
MAX_EVENTS = 6       # `go` has a property per ordered pair of events: 36 for 6
DIRECTIONS = ['left', 'right', 'up', 'down']
RESOURCES = {'puzznic': DIRECTIONS, 'lolo': [*DIRECTIONS, 'shoot'],
             'flipull': ['up', 'down', 'throw'], 'amazing_tater': DIRECTIONS}

HEADER = """\
# The tasks: up-lab benchmark manifest of Planiverse's pure-Python games.
# Written by eval/make_tasks.py; do not edit, change that script.
#
# {count} levels: {games}.
# pNN is a bundled level, kept when breadth-first search solves it in {time} CPU seconds; sNNN is
# drawn by Planiverse's generator from seed NNN. The shortest plan length is `reference_cost`.
# `features` is the task's behaviour space, as BehaviourSpace takes it; the rule behind each
# game's `go` events is in eval/README.md.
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


def solve(game, source, number, seconds):
    """In a process of its own: prints the level's shortest length, initial state and features."""
    resource.setrlimit(resource.RLIMIT_CPU, (seconds, seconds + 1))
    from planiverse.environments import make
    from planiverse.planners.blind import BreadthFirstSearch

    env = make(game, **{source: number})
    state, _ = env.reset()
    plan = BreadthFirstSearch().solve(env).plan
    print(json.dumps({'cost': len(plan) if plan else None, 'state': sorted(map(str, state.literals)),
                      'features': features(game, state.literals)}))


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
    return {'domain': game, 'problem': f'p{number:02}' if source == 'index' else f's{number:03}',
            'args': {'env': game, source: number}, **result}


def bundled(pool, seconds):
    levels = [(game, 'index', index, seconds) for game in GAMES for index in range(LEVELS)]
    results = list(pool.map(lambda level: screen(*level), levels))
    outcomes = Counter((level[0], r if isinstance(r, str) else 'solved') for level, r in zip(levels, results))
    for (game, outcome), n in sorted(outcomes.items()):
        print(f'{game:15}{outcome:10}{n}')
    return [r for r in results if not isinstance(r, str)]


def read_bundled(path):
    """The bundled levels of a tasks.yaml already written."""
    import yaml
    return [{'domain': t['domain'], 'problem': t['problem'], 'args': t['factory_args'],
             'cost': t['reference_cost'], 'features': t['attributes']['features']}
            for t in yaml.safe_load(path.read_text())['tasks'] if 'index' in t['factory_args']]


def generated(pool, game, wanted):
    """The first `wanted` levels, in seed order, that qualify."""
    kept, seen, tried = [], set(), 0
    while len(kept) < wanted and tried < SEEDS:
        batch = range(tried, min(tried + 40, SEEDS))
        tried = batch.stop
        for r in pool.map(lambda seed: screen(game, 'seed', seed, SEED_TIME), batch):
            if not isinstance(r, str) and r['cost'] >= MIN_LENGTH and tuple(r['state']) not in seen:
                seen.add(tuple(r['state']))
                kept.append(r)
    print(f'{game:15}{len(kept[:wanted])} generated, {tried} seeds tried', flush=True)
    return kept[:wanted]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--time', type=int, default=10, help='CPU seconds per bundled level (default: 10)')
    parser.add_argument('--keep', action='store_true', help='keep the bundled levels of the output file')
    parser.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) - 4))
    parser.add_argument('--output', type=Path, default=HERE / 'tasks.yaml')
    parser.add_argument('--level', nargs=3, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.level:
        solve(args.level[0], args.level[1], int(args.level[2]), args.time)
        return
    with ThreadPoolExecutor(args.workers) as pool:
        levels = read_bundled(args.output) if args.keep else bundled(pool, args.time)
        tasks = []
        for game in GAMES:
            own = [t for t in levels if t['domain'] == game]
            tasks += own + generated(pool, game, PER_GAME - len(own))
    kinds = Counter((t['domain'], 'seed' in t['args']) for t in tasks)
    games = ',\n# '.join(f'{g} {kinds[g, False]} bundled and {kinds[g, True]} generated' for g in GAMES)
    lines = [f'  - {{domain: {t["domain"]}, problem: "{t["problem"]}", format: python, factory: "planiverse.up:problem",\n'
             f'     factory_args: {json.dumps(t["args"])}, reference_cost: {t["cost"]},\n'
             f'     attributes: {{features: {json.dumps(t["features"])}}}}}\n' for t in tasks]
    args.output.write_text(HEADER.format(time=args.time, count=len(tasks), games=games) + ''.join(lines))
    print(f'{len(tasks)} tasks in {args.output}')


if __name__ == '__main__':
    main()
