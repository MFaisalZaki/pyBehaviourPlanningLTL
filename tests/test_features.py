"""The lemmas of docs/soundness.md and Theorem 1, on random simulators and LTLf dimensions."""
from flloat.parser.ltlf import LTLfParser
from hypothesis import event, given
from hypothesis import strategies as st

from behaviour_planning_ltl.features import monitor
from conftest import ATOMS, formulas, pairs, worlds

parse = LTLfParser()


@given(formulas(depth=3), st.lists(st.sets(st.sampled_from(ATOMS)), min_size=1, max_size=6))
def test_a3_lemma1_monitor_acceptance_is_ltlf_truth(formula, word):
    m = monitor(formula)
    q = m.dfa.initial_state
    for letter in word:
        q = m.step(q, frozenset(letter))
    assert (q in m.accepting) == parse(formula).truth([{a: a in letter for a in ATOMS} for letter in word], 0)


@given(worlds())
def test_lemma2_merged_prefixes_have_the_same_completions(world):
    by_key = {}
    for prefix, node in world.prefixes.items():
        by_key.setdefault(node.key, []).append(prefix)
    c = world.space.cost_bound
    for group in by_key.values():
        for p in group:
            for q in group:
                room = c - max(len(p), len(q))
                for plan in world.completions(p):
                    suffix = plan[len(p):]
                    if len(suffix) <= room:
                        assert q + suffix in world.plans
                        assert world.behaviour(q + suffix) == world.behaviour(plan)


@given(worlds())
def test_lemma3_verdicts_hold_on_every_completion(world):
    for prefix, node in world.prefixes.items():
        if node.goal:
            continue
        for b in world.reachable(prefix):
            for f, partial, value in zip(world.space.features, node.partials, b.values):
                for verdict, truth in zip(f.verdicts(partial), value):
                    assert verdict is None or verdict == truth


@given(worlds())
def test_lemma4_every_plan_realises_an_admitted_pair(world):
    for plan in world.plans:
        for f, value in zip(world.space.features, world.behaviour(plan).values):
            for i, j in pairs(len(value)):
                assert (value[i], value[j]) in f.pairs[i, j]


@given(worlds())
def test_lemma5_completions_lie_in_the_reach(world):
    for prefix, node in world.prefixes.items():
        if node.goal:
            continue
        for f, partial in zip(world.space.features, node.partials):
            reach = f.reach(partial)
            if reach is not None:
                assert all(b[f.key] in reach for b in world.reachable(prefix))


@given(worlds())
def test_lemma6_upper_bounds_psi_to_every_held_behaviour(world):
    space, behaviours = world.space, world.behaviours
    for prefix, node in world.prefixes.items():
        for b in world.reachable(prefix):
            for h in behaviours:
                assert space.upper(node, h) >= space.psi(b, h) - 1e-12


@given(worlds(), st.data())
def test_theorem1_covered_nodes_complete_only_to_held_behaviours(world, data):
    behaviours = sorted(world.behaviours, key=str)
    held = set(data.draw(st.lists(st.sampled_from(behaviours), unique=True)))
    covered = 0
    for prefix, node in world.prefixes.items():
        if world.space.covered(node, held):
            covered += not node.goal
            assert world.reachable(prefix) <= held
    event(f'non-goal nodes covered: {"some" if covered else "none"}')
