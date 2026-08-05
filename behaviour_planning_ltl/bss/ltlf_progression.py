"""LTLf progression and automaton-style monitoring for behaviour formulae.

Behaviour pruning used to re-evaluate every forbidden formula over the whole
prefix at every search node — O(|prefix|) per node with no reusable state.
This module turns a formula into a deterministic monitor advanced one
transition per successor: the state after reading a prefix is the progressed
formula, and the prefix satisfies the original formula iff the state formula
accepts the empty continuation. That is exactly `flloat`'s finite-trace
`truth()`, computed incrementally (property-tested in
tests/test_progression.py).

`flloat` ships its own `to_automaton()`, but it enumerates every propositional
interpretation of the alphabet up front — 31s for a six-atom behaviour and
unbounded beyond that — so it is unusable here, and `ltlf2dfa` needs the MONA
binary, which the core install must not require. Progression needs neither:
each transition is a syntactic rewrite over the atoms the formula actually
mentions.

For formulae over a small alphabet (`max_atoms` in `BehaviourMonitor`), the
reachable automaton is enumerated once at compile time and a single backward
reachability pass labels every state with its distance to the nearest
accepting state. Stepping and pruning are then table lookups, trap states
(distance = infinity: the behaviour can never fire on this branch) are known
exactly, and the distance is available as a heuristic or novelty feature.
Larger formulae keep the lazy path: transitions are memoised as they are
seen, and traps are detected syntactically (the state simplifies to `false`).
"""

import math
from itertools import product

from flloat.ltlf import (
    LTLfAlways,
    LTLfAnd,
    LTLfAtomic,
    LTLfEquivalence,
    LTLfEventually,
    LTLfFalse,
    LTLfImplies,
    LTLfNext,
    LTLfNot,
    LTLfOr,
    LTLfRelease,
    LTLfTrue,
    LTLfUntil,
    LTLfWeakNext,
)

TRUE = LTLfTrue()
FALSE = LTLfFalse()


# --- simplification -------------------------------------------------------
# Progression only stays bounded if the rewritten formula is folded after
# every step; without constant folding the state grows with the trace and
# state identity (needed to memoise transitions) is lost.

def _key(f):
    return str(f)


def simplify_not(f):
    if isinstance(f, LTLfTrue):
        return FALSE
    if isinstance(f, LTLfFalse):
        return TRUE
    if isinstance(f, LTLfNot):
        return f.f
    return LTLfNot(f)


def _flatten(cls, formulas):
    for f in formulas:
        if isinstance(f, cls):
            yield from _flatten(cls, f.formulas)
        else:
            yield f


def simplify_and(formulas):
    seen, out = set(), []
    for f in _flatten(LTLfAnd, formulas):
        if isinstance(f, LTLfFalse):
            return FALSE
        if isinstance(f, LTLfTrue):
            continue
        k = _key(f)
        if k in seen:
            continue
        seen.add(k)
        out.append(f)
    for f in out:  # φ ∧ ¬φ → false
        if _key(simplify_not(f)) in seen:
            return FALSE
    if not out:
        return TRUE
    if len(out) == 1:
        return out[0]
    return LTLfAnd(sorted(out, key=_key))


def simplify_or(formulas):
    seen, out = set(), []
    for f in _flatten(LTLfOr, formulas):
        if isinstance(f, LTLfTrue):
            return TRUE
        if isinstance(f, LTLfFalse):
            continue
        k = _key(f)
        if k in seen:
            continue
        seen.add(k)
        out.append(f)
    for f in out:  # φ ∨ ¬φ → true
        if _key(simplify_not(f)) in seen:
            return TRUE
    if not out:
        return FALSE
    if len(out) == 1:
        return out[0]
    return LTLfOr(sorted(out, key=_key))


# --- progression ----------------------------------------------------------

def progress(f, true_atoms):
    """One step of finite-trace progression: for a non-empty trace σ·τ,
    σ·τ ⊨ f iff τ ⊨ progress(f, σ). `true_atoms` is the set of atom names
    true in σ; anything absent is false, matching flloat's semantics.

    Strong operators must not become satisfiable-by-trace-end through
    rewriting: X φ requires a next position to exist, so it progresses to
    φ ∧ F(true) — F(true) holds exactly on non-empty traces. Dually WX φ
    progresses to φ ∨ ¬F(true).
    """
    if isinstance(f, LTLfTrue) or isinstance(f, LTLfFalse):
        return f
    if isinstance(f, LTLfAtomic):
        return TRUE if f.s in true_atoms else FALSE
    if isinstance(f, LTLfNot):
        return simplify_not(progress(f.f, true_atoms))
    if isinstance(f, LTLfAnd):
        return simplify_and([progress(sub, true_atoms) for sub in f.formulas])
    if isinstance(f, LTLfOr):
        return simplify_or([progress(sub, true_atoms) for sub in f.formulas])
    if isinstance(f, LTLfImplies):
        # a -> b -> c parses right-associatively: ¬a ∨ (¬b ∨ c)
        rest = f.formulas[-1]
        for sub in reversed(f.formulas[:-1]):
            rest = simplify_or([simplify_not(sub), rest])
        return progress(rest, true_atoms)
    if isinstance(f, LTLfEquivalence):
        a, rest = f.formulas[0], f.formulas[1:]
        b = rest[0] if len(rest) == 1 else LTLfEquivalence(list(rest))
        both = simplify_and([a, b])
        neither = simplify_and([simplify_not(a), simplify_not(b)])
        return progress(simplify_or([both, neither]), true_atoms)
    if isinstance(f, LTLfNext):
        return simplify_and([f.f, LTLfEventually(TRUE)])
    if isinstance(f, LTLfWeakNext):
        return simplify_or([f.f, simplify_not(LTLfEventually(TRUE))])
    if isinstance(f, LTLfUntil):
        # n-ary U is right-associative: a U b U c == a U (b U c)
        head, tail = f.formulas[0], f.formulas[1:]
        rest = tail[0] if len(tail) == 1 else LTLfUntil(list(tail))
        return simplify_or([
            progress(rest, true_atoms),
            simplify_and([progress(head, true_atoms), f]),
        ])
    if isinstance(f, LTLfRelease):
        head, tail = f.formulas[0], f.formulas[1:]
        rest = tail[0] if len(tail) == 1 else LTLfRelease(list(tail))
        return simplify_and([
            progress(rest, true_atoms),
            simplify_or([progress(head, true_atoms), f]),
        ])
    if isinstance(f, LTLfEventually):
        return simplify_or([progress(f.f, true_atoms), f])
    if isinstance(f, LTLfAlways):
        return simplify_and([progress(f.f, true_atoms), f])
    raise TypeError(f"progression does not support {type(f).__name__}: {f}")


def end_eval(f):
    """Does the obligation `f` accept the empty continuation? After a trace
    is fully consumed, the trace satisfies the original formula iff the
    progressed obligation end-evaluates to True. Weak operators (G, R, WX)
    are discharged at trace end; strong ones (F, U, X, atoms) are not.
    """
    if isinstance(f, LTLfTrue):
        return True
    if isinstance(f, LTLfFalse):
        return False
    if isinstance(f, LTLfAtomic):
        return False
    if isinstance(f, LTLfNot):
        return not end_eval(f.f)
    if isinstance(f, LTLfAnd):
        return all(end_eval(sub) for sub in f.formulas)
    if isinstance(f, LTLfOr):
        return any(end_eval(sub) for sub in f.formulas)
    if isinstance(f, LTLfImplies):
        return any(not end_eval(sub) for sub in f.formulas[:-1]) or end_eval(f.formulas[-1])
    if isinstance(f, LTLfEquivalence):
        values = [end_eval(sub) for sub in f.formulas]
        return all(values) or not any(values)
    if isinstance(f, (LTLfNext, LTLfUntil, LTLfEventually)):
        return False
    if isinstance(f, (LTLfWeakNext, LTLfRelease, LTLfAlways)):
        return True
    raise TypeError(f"end_eval does not support {type(f).__name__}: {f}")


class BehaviourMonitor:
    """A forbidden behaviour compiled once, advanced one transition per step.

    States are progressed formulae identified by their canonical string; the
    initial state is the formula itself, `step` advances by one observed
    symbol, `is_accepting` says whether the prefix read so far satisfies the
    behaviour (the prune condition), and `is_dead` whether no continuation
    can ever satisfy it (a trap state: the monitor can be ignored from that
    node down).

    When the formula mentions at most `max_atoms` atoms the reachable
    automaton is enumerated at construction time over the projected alphabet
    and one backward reachability pass from the accepting states fills
    `distance_to_accept` for every state; trap states are the ones no
    accepting state is reachable from. Beyond `max_atoms` — or if the state
    space refuses to close within `max_states` (progression states are
    identified syntactically, so formulae far outside the behaviour grammar
    can keep minting new ones) — the transition function stays lazy and
    traps are the states whose formula folds to `false`.
    """

    def __init__(self, formula, max_atoms=10, max_states=256):
        self.formula = formula
        self.labels = sorted(formula.find_labels())
        self._states = {}          # key -> formula
        self._accepting = {}       # key -> bool
        self._transitions = {}     # (key, projected symbol) -> key
        self._distance = None      # key -> steps to nearest accepting (explicit only)
        self.initial = self._intern(formula)
        self.explicit = len(self.labels) <= max_atoms
        if self.explicit:
            self.explicit = self._compile(max_states)

    def _intern(self, formula):
        key = _key(formula)
        if key not in self._states:
            self._states[key] = formula
            self._accepting[key] = end_eval(formula)
        return key

    def _project(self, symbol):
        """Restrict a {atom: bool} symbol to the atoms the formula mentions.
        Atoms missing from the symbol are false, as in flloat's truth()."""
        return frozenset(a for a in self.labels if symbol.get(a, False))

    def step(self, state_key, symbol):
        return self._step_projected(state_key, self._project(symbol))

    def _step_projected(self, state_key, true_atoms):
        edge = (state_key, true_atoms)
        if edge not in self._transitions:
            self._transitions[edge] = self._intern(progress(self._states[state_key], true_atoms))
        return self._transitions[edge]

    def is_accepting(self, state_key):
        return self._accepting[state_key]

    def is_dead(self, state_key):
        """No continuation from this state can ever satisfy the behaviour."""
        if self._distance is not None:
            return self._distance[state_key] is None and not self._accepting[state_key]
        return isinstance(self._states[state_key], LTLfFalse)

    def distance_to_accept(self, state_key):
        """Steps to the nearest accepting state: 0 when already accepting,
        math.inf when the state is a trap, None when unknown (lazy mode)."""
        if self._accepting[state_key]:
            return 0
        if self._distance is not None:
            d = self._distance[state_key]
            return math.inf if d is None else d
        if self.is_dead(state_key):
            return math.inf
        return None

    def accepts(self, trace):
        """Reference acceptance: progress through the whole trace. Equals
        flloat's formula.truth(trace) for non-empty traces."""
        q = self.initial
        for symbol in trace:
            q = self.step(q, symbol)
        return self.is_accepting(q)

    def _compile(self, max_states):
        """Enumerate the reachable automaton over the projected alphabet,
        then one backward reachability pass from the accepting states.
        Returns False (leaving the monitor lazy) if enumeration passes
        `max_states` without closing."""
        alphabet = [frozenset(combo) for combo in _subsets(self.labels)]
        frontier = [self.initial]
        seen = {self.initial}
        while frontier:
            state = frontier.pop()
            for true_atoms in alphabet:
                nxt = self._step_projected(state, true_atoms)
                if nxt not in seen:
                    if len(seen) >= max_states:
                        return False
                    seen.add(nxt)
                    frontier.append(nxt)

        predecessors = {}
        for (src, _), dst in self._transitions.items():
            predecessors.setdefault(dst, set()).add(src)
        distance = {key: None for key in seen}
        frontier = [key for key in seen if self._accepting[key]]
        for key in frontier:
            distance[key] = 0
        while frontier:
            nxt_frontier = []
            for key in frontier:
                for pred in predecessors.get(key, ()):
                    if distance[pred] is None:
                        distance[pred] = distance[key] + 1
                        nxt_frontier.append(pred)
            frontier = nxt_frontier
        self._distance = distance
        return True

    @property
    def states(self):
        return set(self._states)


def _subsets(items):
    for bits in product((False, True), repeat=len(items)):
        yield tuple(item for item, bit in zip(items, bits) if bit)
