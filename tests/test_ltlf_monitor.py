"""The incremental LTLf monitor: progression must match flloat's truth() bit for
bit, and the compiled artefacts (traps, distances) must mean what they claim."""

import random

import pytest
from flloat.parser.ltlf import LTLfParser

from behaviour_planning_ltl.bss.ltlf_monitor import AssumptionMonitorBank, CompiledBehaviourMonitor

parser = LTLfParser()


def run_monitor(monitor, trace):
    q = monitor.initial()
    for entry in trace:
        q = monitor.step(q, entry)
    return q


def random_traces(atoms, trials, seed):
    rng = random.Random(seed)
    for _ in range(trials):
        length = rng.randint(1, 6)
        yield [{a: rng.random() < 0.5 for a in atoms} for _ in range(length)]


EMITTED_GRAMMAR = [
    # what the built-in dimensions actually produce
    "FG(cost_is_2 & plan_found_cdts)",
    "true & FG(cost_is_5 & plan_found_cdts)",
    "(!seen_b U seen_a)",
    "(!seen_b U seen_a) & (!seen_c U seen_b) & FG(cost_is_4 & plan_found_cdts)",
    "FG(!used_t0 & used_t1 & plan_found_rts)",
    "false",
    "true",
]

CORNER_CASES = [
    # flloat's corners: positional `true`, `!atom` at the end, strong/weak next
    "X(a)",
    "WX(a)",
    "a U (b & X(c))",
    "(a -> F(b)) & G(c | !d)",
    "F(a & F(b & F(c)))",
    "G(!bad)",
]


@pytest.mark.parametrize("formula_text", EMITTED_GRAMMAR + CORNER_CASES)
def test_progression_matches_flloat_truth(formula_text):
    formula = parser(formula_text)
    monitor = CompiledBehaviourMonitor(formula)
    atoms = sorted(monitor.vocabulary) or ["pad"]

    for trace in random_traces(atoms, trials=40, seed=hash(formula_text) % 10_000):
        assert monitor.accepting(run_monitor(monitor, trace)) == formula.truth(trace), (
            f"{formula_text} diverged on {trace}"
        )


def test_large_vocabulary_falls_back_to_progression():
    text = "FG(" + " & ".join(f"used_r{i}" for i in range(12)) + " & plan_found_rts)"
    formula = parser(text)
    monitor = CompiledBehaviourMonitor(formula)

    assert not monitor.explicit, "13 atoms exceed the explicit-DFA bound"
    assert monitor.trap(monitor.initial()) is False, "traps are unknown, so never claimed"
    assert monitor.accepting_distance(monitor.initial()) is None

    atoms = sorted(monitor.vocabulary)
    for trace in random_traces(atoms, trials=25, seed=7):
        assert monitor.accepting(run_monitor(monitor, trace)) == formula.truth(trace)


def test_upward_closed_formula_traps_once_satisfied():
    """(!b U a): once a is seen with no b before, every extension satisfies it —
    accepting and trapped. Seeing b first kills it for good."""
    monitor = CompiledBehaviourMonitor(parser("(!seen_b U seen_a)"))
    q0 = monitor.initial()
    assert not monitor.accepting(q0) and not monitor.trap(q0)

    q_sat = monitor.step(q0, {"seen_a": True, "seen_b": False})
    assert monitor.accepting(q_sat) and monitor.trap(q_sat)

    q_dead = monitor.step(q0, {"seen_a": False, "seen_b": True})
    assert not monitor.accepting(q_dead)
    assert monitor.accepting_distance(q_dead) is None, "no accepting state is reachable"


def test_fg_guarded_behaviours_have_no_traps():
    """The documented caveat: under the free alphabet a completion can always walk
    off the goal, so FG(... & plan_found_*) behaviours are never inevitable and
    the trap cut cannot fire for them (the §2 value machinery prunes those)."""
    monitor = CompiledBehaviourMonitor(parser("FG(cost_is_2 & plan_found_cdts)"))
    assert monitor.explicit
    assert all(not monitor.trap(state) for state in range(len(monitor._states)))


def test_accepting_distance_counts_remaining_steps():
    monitor = CompiledBehaviourMonitor(parser("F(a & F(b))"))
    q0 = monitor.initial()
    assert monitor.accepting_distance(q0) == 1, "one step with a & b together satisfies it"
    q1 = monitor.step(q0, {"a": True, "b": False})
    assert not monitor.accepting(q1)
    assert monitor.accepting_distance(q1) == 1, "still needs b"
    q2 = monitor.step(q1, {"a": False, "b": True})
    assert monitor.accepting_distance(q2) == 0 and monitor.accepting(q2)


def entry(**atoms):
    return atoms


class TestAssumptionMonitorBank:
    def bank(self, assumptions, trap_mode=False):
        return AssumptionMonitorBank(parser, assumptions, {}, trap_mode=trap_mode)

    def test_inactive_without_behaviours_even_when_plans_exist(self):
        """Mirrors __check_assumptions__: no 'behaviours' means no pruning at all."""
        bank = self.bank({"plans": ["(action_move_b1_0)"]})
        assert not bank.active
        assert not bank.prune(bank.initial(), entry(action_move_b1_0=True))

    def test_behaviour_acceptance_prunes_exactly_when_truth_holds(self):
        text = "(FG(cost_is_2 & plan_found_cdts))"
        bank = self.bank({"behaviours": [text]})
        formula = parser(text)
        atoms = ["cost_is_2", "plan_found_cdts"]
        for trace in random_traces(atoms, trials=30, seed=3):
            q = bank.initial()
            for step in trace:
                q = bank.advance(q, step)
            assert bank.prune(q, trace[-1]) == formula.truth(trace)

    def test_plan_subset_test_matches_last_entry_semantics(self):
        """Legacy: a trace whose executed actions contain a forbidden plan's whole
        conjunction is cut, extensions included."""
        bank = self.bank({
            "behaviours": ["(false)"],
            "plans": ["(action_move_b1_0 & action_move_depot_1)"],
        })
        q = bank.initial()
        exact = entry(action_move_b1_0=True, action_move_depot_1=True)
        extension = entry(action_move_b1_0=True, action_move_depot_1=True, action_move_x_2=True)
        prefix = entry(action_move_b1_0=True)
        assert bank.prune(q, exact)
        assert bank.prune(q, extension), "supersets match the subset test"
        assert not bank.prune(q, prefix)

    def test_trap_mode_blocks_collection_only_for_the_exact_sequence(self):
        bank = self.bank({
            "behaviours": ["(false)"],
            "plans": ["(action_move_b1_0 & action_move_depot_1)"],
        }, trap_mode=True)
        exact = entry(action_move_b1_0=True, action_move_depot_1=True, cost_is_2=True)
        extension = entry(action_move_b1_0=True, action_move_depot_1=True, action_move_x_2=True)
        assert not bank.plans_prune(exact), "trap mode never prunes at generation"
        assert bank.collect_blocked(exact)
        assert not bank.collect_blocked(extension), "extensions stay collectable"

    def test_behaviours_compile_once_across_banks(self):
        cache = {}
        text = "(FG(cost_is_2 & plan_found_cdts))"
        first = AssumptionMonitorBank(parser, {"behaviours": [text]}, cache)
        second = AssumptionMonitorBank(parser, {"behaviours": [text]}, cache)
        assert first.monitors[0] is second.monitors[0]
