"""Features, computed along a plan as a partial value. `reach` and `bound`, which drive the
pruning, are asked only about non-goal prefixes: a completion takes at least one more action."""
import re
from itertools import pairwise


class Feature:
    key = ''

    def start(self, env, state):
        raise NotImplementedError

    def step(self, partial, action, state):
        raise NotImplementedError

    def value(self, partial):
        return partial

    def psi(self, a, b):
        """Dissimilarity in [0, 1], 0 iff a == b."""
        raise NotImplementedError

    def reach(self, partial):
        """Every value a completion of this prefix can take, or None if not cheaply listed."""
        return None

    def bound(self, partial, v):
        """An upper bound on psi(w, v) over the values w of this prefix's completions."""
        values = self.reach(partial)
        return 1.0 if values is None else max((self.psi(w, v) for w in values), default=0.0)

    def bind(self, shortest, cost_bound):
        """Told the shortest plan length and the cost bound once the space knows them."""

    def ltl(self, v):
        return f'FG({self.key}_is_{v})'


class GoalOrdering(Feature):
    """The rank of each event's first achievement: how many events were achieved strictly
    before it (ties for the same action), None if never. An event is a prefix of `str(literal)`,
    a compiled regex matched at its start, or a callable on the state."""

    key = 'go'

    def __init__(self, events):
        self.labels = [e if isinstance(e, str) else getattr(e, 'pattern', None) or e.__name__
                       for e in events]
        self.tests = [e if callable(e) else (
            lambda state, p=re.compile(re.escape(e)) if isinstance(e, str) else e:
            any(p.match(str(lit)) for lit in state.literals)) for e in events]

    def start(self, env, state):
        return self.step((None,) * len(self.tests), None, state)

    def step(self, partial, action, state):
        seen = sum(r is not None for r in partial)
        return tuple(seen if r is None and test(state) else r for r, test in zip(partial, self.tests))

    def psi(self, a, b):
        return sum(x != y for x, y in zip(a, b)) / len(a)

    def reach(self, partial):
        # With one event left it is either never achieved or achieved after all the others.
        unseen = [i for i, r in enumerate(partial) if r is None]
        if len(unseen) > 1:
            return None
        return {partial[:i] + (r,) + partial[i + 1:] for i in unseen
                for r in (None, len(partial) - 1)} or {partial}

    def bound(self, partial, v):
        # Ranks of achieved events never change; an unachieved one may still end anywhere.
        return sum(r is None or r != w for r, w in zip(partial, v)) / len(v)

    def ltl(self, v):
        done = sorted((r, label) for r, label in zip(v, self.labels) if r is not None)
        parts = [f'F({a} & {b})' if ra == rb else f'(!{b} U {a})'
                 for (ra, a), (rb, b) in pairwise(done)] or [f'F({d})' for _, d in done]
        parts += [f'G(!{label})' for r, label in zip(v, self.labels) if r is None]
        return ' & '.join(parts) or 'true'


class ResourceCount(Feature):
    """How many distinct resources the actions use: tokens of `str(action)` captured by
    `pattern` (its first group, else the match) or returned by a callable on the action.
    n is the number of listed `resources`, or else `max`, which must cap the count."""

    key = 'ru'

    def __init__(self, pattern, resources=None, max=None):
        if resources is None and max is None:
            raise ValueError("ru needs either the listed resources or a max count")
        self.tokens = pattern if callable(pattern) else (
            lambda action, p=re.compile(pattern): (m.group(m.lastindex or 0) for m in p.finditer(str(action))))
        self.resources = None if resources is None else frozenset(resources)
        self.n = max if resources is None else len(self.resources)

    def start(self, env, state):
        return frozenset()

    def step(self, partial, action, state):
        new = set(self.tokens(action))
        return partial | (new if self.resources is None else new & self.resources)

    def value(self, partial):
        return len(partial)

    def psi(self, a, b):
        return min(1.0, abs(a - b) / (self.n - 1 if self.n > 1 else 1))

    def reach(self, partial):
        return range(len(partial), self.n + 1)

    def ltl(self, v):
        return f'FG(resources_used_is_{v})'


class Cost(Feature):
    """Plan length; psi is the difference over (cost bound - shortest), 0 if that is 0."""

    key = 'cost'
    shortest = cost_bound = 0

    def bind(self, shortest, cost_bound):
        self.shortest, self.cost_bound = shortest, cost_bound

    def start(self, env, state):
        return 0

    def step(self, partial, action, state):
        return partial + 1

    def psi(self, a, b):
        span = self.cost_bound - self.shortest
        # Clamped: a reference length that is not the optimum admits shorter plans.
        return min(1.0, abs(a - b) / span) if span else 0.0

    def reach(self, partial):
        return range(partial + 1, self.cost_bound + 1)

    def ltl(self, v):
        return f'FG(cost_is_{v})'


FEATURES = {'go': GoalOrdering, 'ru': ResourceCount, 'cost': Cost}


def make_feature(spec):
    """A Feature from itself, a key (`'cost'`) or a key with options (`('go', {...})`)."""
    if isinstance(spec, Feature):
        return spec
    key, options = (spec, {}) if isinstance(spec, str) else spec
    if key not in FEATURES:
        raise ValueError(f"Unknown feature {key!r}; known: {sorted(FEATURES)}")
    return FEATURES[key](**options)
