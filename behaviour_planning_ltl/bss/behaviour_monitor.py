"""Incremental monitoring of the forbidden set: a product of per-behaviour automata.

One ``BehaviourAutomaton`` per forbidden behaviour formula, compiled once when the
assumption is added (``BehaviorSpaceLTL`` caches compilations across the outer loop's
``check()`` calls). A monitor state is the tuple of per-behaviour residuals; advancing
is one progression step per behaviour, so behaviour pruning costs O(1) per node instead
of re-evaluating every formula over the whole prefix.

The forbidden-plans assumption ("do not return an action sequence extending an already
returned plan") is propositional over the current step's accumulated ``action_*`` atoms,
exactly as the published check evaluated it on ``trace[-1]``; it needs no automaton.
"""

from behaviour_planning_ltl.bss import ltl_progression


class BehaviourMonitor:
    def __init__(self, automata, plan_formulas):
        """`automata`: list of BehaviourAutomaton. `plan_formulas`: parsed propositional
        formulas (tuple representation), one per forbidden plan."""
        self.automata = list(automata)
        self.plan_formulas = list(plan_formulas)

    def initial(self):
        return tuple(a.initial for a in self.automata)

    def advance(self, ms, atoms):
        return tuple(a.step(q, atoms) for a, q in zip(self.automata, ms))

    def is_forbidden(self, ms, atoms):
        """Reproduces the published check exactly: the prefix currently satisfies some
        forbidden behaviour, or the action history extends an already returned plan."""
        if any(ltl_progression.truth(f, [atoms]) for f in self.plan_formulas):
            return True
        return any(a.accepts(q) for a, q in zip(self.automata, ms))

    def is_doomed(self, ms):
        """Sound trap-state prune: some forbidden behaviour can no longer be avoided —
        every completion through this node satisfies it."""
        return any(a.inevitable(q) for a, q in zip(self.automata, ms))

    def signature(self, ms):
        """Small hashable key for the (state, q) closed list."""
        return tuple(a.intern(q) for a, q in zip(self.automata, ms))

    def distances(self, ms):
        """Per-behaviour steps-to-acceptance (None where analysis is unavailable).
        Exposed as a free heuristic/novelty feature; how close each forbidden behaviour
        is to being re-entered."""
        return tuple(a.distance(q) for a, q in zip(self.automata, ms))
