"""The toy simulator is the one in examples/custom_simulator.py; brute force enumerates every
plan within a cost bound so that the planners can be checked against it."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / 'examples'))

from custom_simulator import FEATURES, ROUTE, DeliveryEnv  # noqa: E402

from behaviour_planning_ltl import Behaviour, BehaviourSpace  # noqa: E402

ALL_FEATURES = FEATURES + [ROUTE, 'cost']


def enumerate_plans(space):
    """Every plan within the space's cost bound, stopping at its goal, as
    `{actions: final partials}`, and the partials of every prefix, `{actions: partials}`."""
    env, features = space.env, space.features
    plans, prefixes = {}, {}

    def dfs(state, partials, actions):
        prefixes[actions] = partials
        if env.is_goal(state):
            plans[actions] = partials
            return
        if len(actions) == space.cost_bound:
            return
        for action, child in env.successors(state):
            if env.is_goal(child) or not env.is_terminal(child):
                dfs(child, tuple(f.step(p, action, child) for f, p in zip(features, partials)),
                    actions + (action,))

    state, _ = env.reset()
    dfs(state, tuple(f.start(env, state) for f in features), ())
    return plans, prefixes


def behaviour_of(space, partials):
    return Behaviour(space.keys, tuple(f.value(p) for f, p in zip(space.features, partials)))


def prepared_space(features=ALL_FEATURES, quality_bound=2.0, env=None):
    from planiverse.planners.width.result import Budget
    space = BehaviourSpace(env or DeliveryEnv(), features, quality_bound=quality_bound)
    assert space.prepare(Budget().start()) is None
    return space
