"""The progression engine must agree with flloat's truth() — flloat is the reference
semantics the legacy pruning uses, so any divergence would silently change which nodes
get pruned once the progression monitor is switched on."""

import random

import pytest
from flloat.parser.ltlf import LTLfParser

from behaviour_planning_ltl.bss.ltl_progression import (
    FALSE,
    TRUE,
    BehaviourAutomaton,
    eps_accept,
    parse,
    progress,
    truth,
)

# The shapes the shipped dimensions actually emit, plus operator coverage for custom ones.
FORMULAS = [
    "FG(cost_is_2 & plan_found_cdts)",
    "FG(used_a & !used_b & plan_found_rts)",
    "(!b U a)",
    "(!b U a) & (!c U b)",
    "FG(cost_is_3 & pf) & (!g2 U g1)",
    "true",
    "false",
    "G(!bad)",
    "F(done)",
    "a U b",
    "X(G a)",
    "WX(a)",  # weak next
    "last",
    "(a -> F b)",
    "!(F a) | G(b)",
]

ATOMS = ["a", "b", "c", "g1", "g2", "pf", "bad", "done", "cost_is_2", "cost_is_3", "plan_found_cdts", "used_a", "used_b", "plan_found_rts"]


def random_trace(rng, length):
    return [{atom: rng.random() < 0.4 for atom in ATOMS} for _ in range(length)]


@pytest.mark.parametrize("formula", FORMULAS)
def test_progression_matches_flloat_on_random_traces(formula):
    flloat_formula = LTLfParser()(formula)
    ours = parse(formula)
    rng = random.Random(1234)

    for length in range(1, 7):
        for _ in range(10):
            trace = random_trace(rng, length)
            assert truth(ours, trace) == flloat_formula.truth(trace), (formula, trace)


def test_prefix_verdicts_match_flloat_along_the_trace():
    """The monitor's per-step accept flag must equal truth() on every prefix — that is
    the exact contract the incremental pruner relies on."""
    formula = "FG(cost_is_2 & plan_found_cdts) & (!b U a)"
    flloat_formula = LTLfParser()(formula)
    rng = random.Random(99)

    for _ in range(25):
        trace = random_trace(rng, 6)
        q = parse(formula)
        for cut in range(1, len(trace) + 1):
            q = progress(q, trace[cut - 1])
            assert eps_accept(q) == flloat_formula.truth(trace[:cut])


def test_strong_next_is_strict_at_end_of_trace():
    assert truth(parse("X(G a)"), [{"a": True}]) is False
    assert truth(parse("X(G a)"), [{"a": True}, {"a": True}]) is True


def test_weak_next_is_true_at_end_of_trace():
    assert truth(parse("WX(a)"), [{"a": False}]) is True
    assert truth(parse("WX(a)"), [{"a": False}, {"a": False}]) is False


def test_missing_atoms_read_as_false():
    assert truth(parse("F(zzz)"), [{}]) is False
    assert truth(parse("G(!zzz)"), [{}, {}]) is True


def test_satisfied_until_stays_satisfied_under_extension():
    """Witnessed U-formulas are monotone — the property that makes early pruning of
    unguarded ordering behaviours sound."""
    q = progress(parse("(!b U a)"), {"a": True})
    assert eps_accept(q)
    q2 = progress(q, {"b": True})
    assert eps_accept(q2), "a later b must not retract a witnessed ordering"


class TestAutomatonAnalysis:
    def test_fg_behaviour_has_two_states(self):
        aut = BehaviourAutomaton("FG(c & pf)")
        assert aut.analysis_ok
        q0 = aut.initial
        q1 = aut.step(q0, {"c": True, "pf": True})
        assert not aut.accepts(q0)
        assert aut.accepts(q1)
        assert aut.step(q1, {"c": False}) == q0
        assert aut.step(q1, {"c": True, "pf": True}) == q1

    def test_fg_behaviour_is_never_inevitable(self):
        """The DFA treats the alphabet as free — cost could 'go back down' — so the trap
        prune cannot fire for FG behaviours. That early prune is reachable_values()'s job."""
        aut = BehaviourAutomaton("FG(c & pf)")
        q1 = aut.step(aut.initial, {"c": True, "pf": True})
        assert not aut.inevitable(aut.initial)
        assert not aut.inevitable(q1)
        assert not aut.never(aut.initial)

    def test_until_witnessed_is_inevitable(self):
        aut = BehaviourAutomaton("(!b U a)")
        q = aut.step(aut.initial, {"a": True})
        assert q == TRUE
        assert aut.accepts(q)
        assert aut.inevitable(q)

    def test_until_violated_is_never_satisfiable(self):
        aut = BehaviourAutomaton("(!b U a)")
        q = aut.step(aut.initial, {"b": True})
        assert q == FALSE
        assert aut.never(q)
        assert not aut.inevitable(q)
        assert aut.distance(q) is None

    def test_distance_counts_steps_to_acceptance(self):
        aut = BehaviourAutomaton("(!b U a)")
        assert aut.distance(aut.initial) == 1  # one a-step satisfies it
        assert aut.distance(TRUE) == 0

    def test_inevitable_states_have_no_rejecting_completion(self):
        """Soundness of the trap prune, checked against the explicit graph: from an
        inevitable state, every random walk stays accepting."""
        aut = BehaviourAutomaton("(!b U a) & (!c U b)")
        assert aut.analysis_ok
        rng = random.Random(7)
        q = aut.initial
        for step in [{"a": True}, {"b": True}]:
            q = aut.step(q, step)
        assert aut.inevitable(q)
        for _ in range(50):
            walk = q
            for _ in range(rng.randrange(0, 5)):
                walk = aut.step(walk, {atom: rng.random() < 0.5 for atom in ["a", "b", "c"]})
            assert aut.accepts(walk)

    def test_analysis_unavailable_past_atom_budget_but_monitor_still_works(self):
        wide = " & ".join(f"F(p{i})" for i in range(12))
        aut = BehaviourAutomaton(wide, max_atoms=6)
        assert not aut.analysis_ok
        assert not aut.inevitable(aut.initial)
        assert not aut.never(aut.initial)
        assert aut.distance(aut.initial) is None
        q = aut.initial
        for i in range(12):
            q = aut.step(q, {f"p{i}": True})
        assert aut.accepts(q)

    def test_chain_compiles_fast(self):
        """The whole reason for progression: flloat's to_automaton() needs ~18s here."""
        import time

        start = time.perf_counter()
        aut = BehaviourAutomaton(" & ".join(f"(!g{i + 1} U g{i})" for i in range(5)))
        assert time.perf_counter() - start < 1.0
        assert aut.analysis_ok


def test_constant_states_short_circuit():
    aut = BehaviourAutomaton("(!b U a)")
    assert aut.step(TRUE, {"b": True}) == TRUE
    assert aut.step(FALSE, {"a": True}) == FALSE


def test_implication_expansion_matches_correct_semantics():
    # flloat's LTLfImplies.truth is buggy (see the monkeypatch in paper_experiments);
    # progression expands -> propositionally and gets the textbook answer.
    f = parse("(a -> F b)")
    assert truth(f, [{"a": False}]) is True
    assert truth(f, [{"a": True}, {"b": True}]) is True
    assert truth(f, [{"a": True}, {"b": False}]) is False
