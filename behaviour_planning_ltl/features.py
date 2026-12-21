"""Features: one dimension of the behaviour space each, computed incrementally along a plan.

A feature carries a *partial value* from the initial state to the goal. `bound` is what makes
early pruning possible: it caps the dissimilarity any completion of a prefix can still reach
to a given value, so a prefix whose bound to a held behaviour is 0 can only end in that
behaviour and need not be expanded.
"""
import re
from itertools import pairwise


class Feature:
    key = ''

    def start(self, env, state):
        """The partial value at the initial state."""
        raise NotImplementedError

    def step(self, partial, action, state):
        """The partial value after applying `action` and reaching `state`."""
        raise NotImplementedError

    def value(self, partial):
        """The value of a plan that ends here (at a goal)."""
        return partial

    def psi(self, a, b):
        """Dissimilarity in [0, 1], 0 iff a == b."""
        raise NotImplementedError

    def bound(self, partial, v):
        """An upper bound on psi(value(q), v) over every extension q of this prefix."""
        return 1.0

    def bind(self, shortest, cost_bound):
        """Told by the space once the shortest plan length and the cost bound are known."""

    def ltl(self, v):
        return f'FG({self.key}_is_{v})'


class GoalOrdering(Feature):
    """The order in which `events` are first achieved, as a rank vector: an event's rank is
    the number of events achieved strictly before it (events achieved by the same action
    tie), None if never achieved. An event is a prefix of `str(literal)` or a compiled regex
    matched at its start, for some literal of the state, or else a callable on the state."""

    key = 'go'

    def __init__(self, events):
        self.labels = [e if isinstance(e, str) else getattr(e, 'pattern', None) or e.__name__
                       for e in events]
        self.tests = [self._test(e) for e in events]

    @staticmethod
    def _test(event):
        if callable(event):
            return event
        pattern = re.compile(re.escape(event)) if isinstance(event, str) else event
        return lambda state: any(pattern.match(str(lit)) for lit in state.literals)

    def start(self, env, state):
        return self.step((None,) * len(self.tests), None, state)

    def step(self, partial, action, state):
        seen = sum(r is not None for r in partial)
        if seen == len(partial):
            return partial
        return tuple(seen if r is None and test(state) else r for r, test in zip(partial, self.tests))

    def psi(self, a, b):
        return sum(x != y for x, y in zip(a, b)) / len(a)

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
    """The number of distinct resources a plan's actions use. A resource is a token taken
    from `str(action)` by the first group of `pattern` (or the whole match), or produced by
    a callable action -> iterable of tokens. With `resources` listed, only those count and n
    is their number; otherwise `max` must cap how many distinct tokens a plan can use."""

    key = 'ru'

    def __init__(self, pattern, resources=None, max=None):
        if resources is None and max is None:
            raise ValueError("ru needs either the listed resources or a max count")
        self.tokens = pattern if callable(pattern) else self._finder(re.compile(pattern))
        self.resources = None if resources is None else frozenset(resources)
        self.n = len(self.resources) if resources is not None else max
        self.scale = self.n - 1 if self.n > 1 else 1

    @staticmethod
    def _finder(pattern):
        return lambda action: (m.group(m.lastindex or 0) for m in pattern.finditer(str(action)))

    def start(self, env, state):
        return frozenset()

    def step(self, partial, action, state):
        new = set(self.tokens(action))
        if self.resources is not None:
            new &= self.resources
        return partial | new

    def value(self, partial):
        return len(partial)

    def psi(self, a, b):
        return min(1.0, abs(a - b) / self.scale)

    def bound(self, partial, v):
        # The count only grows, from what is used so far up to n.
        c = len(partial)
        return min(1.0, max(abs(c - v), abs(self.n - v)) / self.scale)

    def ltl(self, v):
        return f'FG(resources_used_is_{v})'


class Cost(Feature):
    """Plan length. psi is the difference over the width of the admitted range
    [shortest, cost bound], 0 when that range is a single length."""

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
        return min(1.0, abs(a - b) / span) if span else 0.0

    def bound(self, partial, v):
        # The final length lies in [partial, cost bound]. A reference length that is not the
        # optimum may admit shorter plans, hence `partial` rather than `shortest` as the floor.
        return max(self.psi(partial, v), self.psi(self.cost_bound, v))

    def ltl(self, v):
        return f'FG(cost_is_{v})'


FEATURES = {'go': GoalOrdering, 'ru': ResourceCount, 'cost': Cost}


def make_feature(spec):
    """A Feature from itself, a key (`'cost'`) or a key with its options (`('go', {...})`)."""
    if isinstance(spec, Feature):
        return spec
    key, options = (spec, {}) if isinstance(spec, str) else spec
    if key not in FEATURES:
        raise ValueError(f"Unknown feature {key!r}; known: {sorted(FEATURES)}")
    return FEATURES[key](**options)
