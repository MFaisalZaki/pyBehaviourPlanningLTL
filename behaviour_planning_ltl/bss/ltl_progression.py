"""In-house LTLf progression: incremental behaviour monitoring without MONA or sympy.

Why this exists. Behaviour pruning re-evaluates each forbidden formula over the whole
prefix at every search node — O(|prefix|) per node with no reusable state. The standard
fix is to compile each formula to a DFA once and carry one automaton state per node, but
both available constructions are unusable here: ``ltlf2dfa`` needs the MONA binary, and
``flloat.to_automaton()`` routes through sympy and takes ~18 s for a five-predicate
ordering chain. LTLf *progression* is equivalent to DFA monitoring — the monitor state is
the residual formula, advanced one rewrite per step — and needs no up-front construction.

The explicit automaton is still wanted for two things progression alone cannot answer:
trap-state analysis ("can this formula still be satisfied / avoided from here?") and the
distance from the current state to the nearest accepting state. Both come from a lazy
exploration of the progression state graph over the formula's *own* atoms, bounded by a
budget; when the budget is exceeded the monitor keeps working and only the analysis is
reported unavailable.

Semantics. Formulas are evaluated over finite, non-empty traces with the same convention
as ``flloat``'s ``truth()`` (strict X, weak N, F/U require an actual occurrence, G/R are
end-of-trace-true). ``test_ltl_progression.py`` cross-checks progression verdicts against
``flloat`` on the formula shapes the dimensions emit.

Representation. A formula is a nested tuple — hashable, canonical, directly usable as a
dict key / monitor state:

    ("true",) | ("false",) | ("live",) | ("atom", name) | ("not", f)
    ("and", (f, ...)) | ("or", (f, ...))
    ("next", f) | ("wnext", f) | ("until", f, g) | ("release", f, g)
    ("eventually", f) | ("always", f)

``("live",)`` is internal: it asserts "at least one more step exists" and is what makes
strong next strict at the end of the trace (progressing X f yields f & live).
"""

from functools import lru_cache
from itertools import product as _iter_product

from flloat.parser.ltlf import LTLfParser

TRUE = ("true",)
FALSE = ("false",)
LIVE = ("live",)


def atom(name):
    return ("atom", name)


def mk_not(f):
    if f == TRUE:
        return FALSE
    if f == FALSE:
        return TRUE
    if f[0] == "not":
        return f[1]
    return ("not", f)


def _mk_junction(op, unit, absorber, fs):
    flat = []
    for f in fs:
        if f == absorber:
            return absorber
        if f == unit:
            continue
        if f[0] == op:
            flat.extend(f[1])
        else:
            flat.append(f)
    members = set(flat)
    for f in members:
        if mk_not(f) in members:  # f & !f == false, f | !f == true
            return absorber
    ordered = tuple(sorted(members))
    if not ordered:
        return unit
    if len(ordered) == 1:
        return ordered[0]
    return (op, ordered)


def mk_and(fs):
    return _mk_junction("and", TRUE, FALSE, fs)


def mk_or(fs):
    return _mk_junction("or", FALSE, TRUE, fs)


def from_flloat(f):
    """Convert a parsed flloat formula into the tuple representation.

    Implication and equivalence are expanded propositionally here, which sidesteps the
    known bug in ``flloat.LTLfImplies.truth`` (see the monkeypatch in
    ``paper_experiments/env_dependent_dims.py``).
    """
    import flloat.ltlf as lf

    if isinstance(f, lf.LTLfTrue):
        return TRUE
    if isinstance(f, lf.LTLfFalse):
        return FALSE
    if isinstance(f, lf.LTLfAtomic):
        return atom(str(f.s))
    if isinstance(f, lf.LTLfNot):
        return mk_not(from_flloat(f.f))
    if isinstance(f, lf.LTLfAnd):
        return mk_and([from_flloat(g) for g in f.formulas])
    if isinstance(f, lf.LTLfOr):
        return mk_or([from_flloat(g) for g in f.formulas])
    if isinstance(f, lf.LTLfImplies):
        # a -> b -> c associates as a -> (b -> c)
        result = from_flloat(f.formulas[-1])
        for g in reversed(f.formulas[:-1]):
            result = mk_or([mk_not(from_flloat(g)), result])
        return result
    if isinstance(f, lf.LTLfEquivalence):
        parts = [from_flloat(g) for g in f.formulas]
        result = parts[0]
        for g in parts[1:]:
            result = mk_and([mk_or([mk_not(result), g]), mk_or([mk_not(g), result])])
        return result
    if isinstance(f, lf.LTLfNext):
        return ("next", from_flloat(f.f))
    if isinstance(f, lf.LTLfWeakNext):
        return ("wnext", from_flloat(f.f))
    if isinstance(f, lf.LTLfUntil):
        result = from_flloat(f.formulas[-1])
        for g in reversed(f.formulas[:-1]):
            result = ("until", from_flloat(g), result)
        return result
    if isinstance(f, lf.LTLfRelease):
        result = from_flloat(f.formulas[-1])
        for g in reversed(f.formulas[:-1]):
            result = ("release", from_flloat(g), result)
        return result
    if isinstance(f, lf.LTLfEventually):
        return ("eventually", from_flloat(f.f))
    if isinstance(f, lf.LTLfAlways):
        return ("always", from_flloat(f.f))
    if isinstance(f, lf.LTLfLast):
        return ("wnext", FALSE)  # last == WX(false): true exactly at the final position
    raise TypeError(f"Unsupported LTLf construct for progression: {type(f).__name__} ({f})")


_parser = LTLfParser()


@lru_cache(maxsize=4096)
def parse(formula_str):
    """Parse an LTLf string (flloat grammar) into the tuple representation."""
    return from_flloat(_parser(formula_str))


def progress(f, interpretation):
    """One progression step: the residual obligation after observing `interpretation`.

    `interpretation` maps atom names to booleans; missing atoms read as False, matching
    how the dimensions emit sparse per-step dictionaries.
    """
    op = f[0]
    if op in ("true", "false"):
        return f
    if op == "live":
        return TRUE
    if op == "atom":
        return TRUE if interpretation.get(f[1], False) else FALSE
    if op == "not":
        return mk_not(progress(f[1], interpretation))
    if op == "and":
        return mk_and([progress(g, interpretation) for g in f[1]])
    if op == "or":
        return mk_or([progress(g, interpretation) for g in f[1]])
    if op == "next":
        return mk_and([f[1], LIVE])
    if op == "wnext":
        return mk_or([f[1], mk_not(LIVE)])
    if op == "until":
        a, b = f[1], f[2]
        return mk_or([progress(b, interpretation), mk_and([progress(a, interpretation), f])])
    if op == "release":
        a, b = f[1], f[2]
        return mk_and([progress(b, interpretation), mk_or([progress(a, interpretation), f])])
    if op == "eventually":
        return mk_or([progress(f[1], interpretation), f])
    if op == "always":
        return mk_and([progress(f[1], interpretation), f])
    raise ValueError(f"Unknown operator {op!r}")


def eps_accept(f):
    """Does the trace consumed so far satisfy the original formula?

    This is end-of-trace acceptance of the residual: temporal obligations that demand a
    future occurrence (atom, X, F, U, live) fail; universal ones (N, G, R) succeed.
    """
    op = f[0]
    if op == "true":
        return True
    if op in ("false", "live", "atom", "next", "until", "eventually"):
        return False
    if op == "not":
        return not eps_accept(f[1])
    if op == "and":
        return all(eps_accept(g) for g in f[1])
    if op == "or":
        return any(eps_accept(g) for g in f[1])
    if op in ("wnext", "release", "always"):
        return True
    raise ValueError(f"Unknown operator {op!r}")


def truth(f, trace):
    """Evaluate `f` over a finite trace by folding progression. Matches flloat.truth()."""
    q = f
    for step in trace:
        q = progress(q, step)
    return eps_accept(q)


def collect_atoms(f):
    op = f[0]
    if op == "atom":
        return {f[1]}
    if op in ("true", "false", "live"):
        return set()
    if op in ("and", "or"):
        out = set()
        for g in f[1]:
            out |= collect_atoms(g)
        return out
    if op in ("not", "next", "wnext", "eventually", "always"):
        return collect_atoms(f[1])
    if op in ("until", "release"):
        return collect_atoms(f[1]) | collect_atoms(f[2])
    raise ValueError(f"Unknown operator {op!r}")


class BehaviourAutomaton:
    """A progression monitor for one formula, with optional explicit-graph analysis.

    Monitoring (``step``/``accepts``) always works and is exact. The analysis —
    ``inevitable`` (every completion satisfies the formula), ``never`` (no completion
    can), ``distance`` (fewest steps to an accepting state) — needs the explicit state
    graph, which is explored over assignments to the formula's own atoms. Exploration is
    abandoned past ``max_atoms``/``max_transitions``: the alphabet the DFA sees is free,
    so state counts are worst-case exponential, and a missing analysis only costs
    pruning opportunities, never soundness (``inevitable``/``never`` report False,
    ``distance`` None).
    """

    def __init__(self, formula, max_atoms=10, max_states=4096, max_transitions=100_000):
        if isinstance(formula, str):
            formula = parse(formula)
        self.initial = formula
        self.atoms = sorted(collect_atoms(formula))
        self.analysis_ok = False
        self._inevitable = frozenset()
        self._never = frozenset()
        self._distance = {}
        self._intern = {}
        if len(self.atoms) <= max_atoms:
            self._explore(max_states, max_transitions)

    def intern(self, q):
        """Stable small integer id for a monitor state (for compact closed-list keys)."""
        idx = self._intern.get(q)
        if idx is None:
            idx = len(self._intern)
            self._intern[q] = idx
        return idx

    # -- monitoring ------------------------------------------------------------
    def step(self, q, interpretation):
        if q == TRUE or q == FALSE:
            return q
        return progress(q, interpretation)

    def accepts(self, q):
        return eps_accept(q)

    # -- analysis --------------------------------------------------------------
    def inevitable(self, q):
        """True only if every completion (including the empty one) satisfies the formula.

        This is the trap-state condition stated on the complement: no rejecting state is
        reachable from q. Pruning on it is sound for a *forbidden* behaviour — nothing
        reachable from here can avoid it.
        """
        return self.analysis_ok and q in self._inevitable

    def never(self, q):
        """True only if no completion can satisfy the formula (accepting unreachable)."""
        return self.analysis_ok and q in self._never

    def distance(self, q):
        """Fewest steps from q to an accepting state; None if unknown or unreachable."""
        if not self.analysis_ok:
            return None
        return self._distance.get(q)

    def _explore(self, max_states, max_transitions):
        states = {self.initial}
        successors = {}
        frontier = [self.initial]
        interpretations = [dict(zip(self.atoms, bits)) for bits in _iter_product((False, True), repeat=len(self.atoms))]
        evaluated = 0
        while frontier:
            q = frontier.pop()
            succs = set()
            for interpretation in interpretations:
                evaluated += 1
                if evaluated > max_transitions:
                    return
                succs.add(self.step(q, interpretation))
            successors[q] = succs
            for nxt in succs:
                if nxt not in states:
                    if len(states) >= max_states:
                        return
                    states.add(nxt)
                    frontier.append(nxt)

        predecessors = {q: set() for q in states}
        for q, succs in successors.items():
            for nxt in succs:
                predecessors[nxt].add(q)

        accepting = {q for q in states if eps_accept(q)}
        distance = {q: 0 for q in accepting}
        frontier = list(accepting)
        while frontier:
            nxt_frontier = []
            for q in frontier:
                for prev in predecessors[q]:
                    if prev not in distance:
                        distance[prev] = distance[q] + 1
                        nxt_frontier.append(prev)
            frontier = nxt_frontier

        can_reach_reject = set(states - accepting)
        frontier = list(can_reach_reject)
        while frontier:
            nxt_frontier = []
            for q in frontier:
                for prev in predecessors[q]:
                    if prev not in can_reach_reject:
                        can_reach_reject.add(prev)
                        nxt_frontier.append(prev)
            frontier = nxt_frontier

        self._distance = distance
        self._never = frozenset(states - distance.keys())
        self._inevitable = frozenset(states - can_reach_reject)
        self.analysis_ok = True
