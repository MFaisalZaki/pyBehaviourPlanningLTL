# 6. Search configurations: DFA monitoring, h_B, and BFWS

Everything in this tutorial is **opt-in**. A planner built without a config —
`ForbiddenBehaviorLTLPlanner(env, dimensions)` — behaves exactly as the paper
ran it, and every flag's default preserves that output, so the published
experiments reproduce on defaults. The flags exist so the three improvements
described below can be measured against the baseline rather than silently
replacing it.

```python
from behaviour_planning_ltl.bss.search_config import SearchConfig
from behaviour_planning_ltl.fbi.planner import ForbiddenBehaviorLTLPlanner

config = SearchConfig(search='bfws', monitor='dfa', early_prune=True)
planner = ForbiddenBehaviorLTLPlanner(env, dimensions, config=config)
plans = planner.plan(5)
planner.statistics()   # expansions, expansions_per_behaviour, plans_per_1000_expansions, ...
```

| Flag | Default | Options |
|------|---------|---------|
| `monitor` | `'formula'` | `'dfa'` — compile forbidden behaviours once, prune by table lookup |
| `search` | `'iw'` | `'bfws'` — best-first width search over the behaviour space |
| `novelty_rule` | `'legacy'` | `'standard'` — the corrected IW novelty test |
| `early_prune` | `False` | `True` — prune when every completion's behaviour is forbidden |
| `heuristic` | `'attract'` | `'coverage'`, `'none'` (BFWS tie-break only) |

## `monitor='dfa'`: compile behaviours once

The default re-evaluates every forbidden LTLf formula over the whole prefix
at every search node — O(|prefix|) per node per behaviour, with nothing
reused between a node and its children. With `monitor='dfa'` each behaviour
is compiled **once, when its assumption first arrives**, into a deterministic
monitor built by LTLf progression
([`bss/ltlf_progression.py`](../behaviour_planning_ltl/bss/ltlf_progression.py)).
Each search node carries the monitors' states; a successor advances them by
one transition using the same per-step atom dicts the dimensions already
produce, and pruning is a lookup. The monitor's acceptance is
property-tested against `flloat`'s `truth()`
([`tests/test_progression.py`](../tests/test_progression.py)), and the
integration suite checks the Baking sweep is reproduced expansion-for-expansion.

Why progression and not an off-the-shelf automaton? `flloat`'s own
`to_automaton()` enumerates every interpretation of the alphabet up front —
31 seconds for one six-atom behaviour — and `ltlf2dfa` needs the MONA
binary, which the core install must not require. Progression is per-observed-
symbol and needs neither. For formulae over at most
`max_explicit_dfa_atoms` atoms (default 10) the reachable automaton is still
enumerated eagerly, and one backward reachability pass labels every state
with its **distance to the nearest accepting state** — which also identifies
the **trap states** (distance ∞: the behaviour can never fire on this
branch). The distance is exposed as
`BehaviourMonitor.distance_to_accept(q)`, free to use as a heuristic term or
novelty feature.

Two things change alongside the monitors, deliberately:

* **The closed list is keyed on `(literals, monitor states)`.** The real
  search space is S × Q: the same physical state reached via a different
  behaviour prefix is a different node. Keyed on literals alone, the second
  arrival is discarded and its behaviours are lost — a completeness leak in
  the thing the paper measures.
  [`test_search_configs.py`](../tests/test_search_configs.py) shows a
  two-arm diamond where the literals-only key drops one of two behaviours
  and the `(literals, q)` key recovers it.
* **Behaviour pruning runs before novelty.** It is a table lookup now —
  cheaper than the set-difference novelty test — and it is the sound check:
  a state it prunes must not consume the novelty table, or a later branch to
  the same atoms via an unforbidden behaviour is wrongly judged stale.

A caveat to know about: the automaton treats the atom alphabet as free — it
does not know that cost never decreases or that resource atoms are never
retracted. Pruning timing is therefore exactly the formulae's own: guarded
behaviours (`FG(... & plan_found_*)`) fire only at goal states, and the
monotonicity knowledge that would fire earlier belongs to the dimensions —
which is what `reachable_values()` supplies.

> [!IMPORTANT]
> The prefix-pruning the planner has always done is sound for the three
> built-in dimensions: cost and resources are guarded by `plan_found_*`
> (they can only match at a goal state), and goal-predicate orderings latch
> (once the order is witnessed it cannot un-happen). A custom dimension that
> emits **unguarded, non-latching** atoms — say `FG(cost_is_5)` with no
> guard — makes prefix evaluation read "cost is 5 right now" as "the
> behaviour is cost 5" and prunes branches that would have gone on to cost
> 7. Guard your formulae or make their atoms latch; this applies to both
> monitor modes equally.

## `early_prune=True`: R(n) ⊆ F through the dimensions

A dimension can implement `reachable_values(prefix, limit)` — an
over-approximation of the behaviour values reachable by **any completion**
of a prefix (see [Behaviour dimensions](02-behaviour-dimensions.md#the-behaviour-value-protocol)).
With it, the planner can prune a node as soon as *every* completion lands on
an already-forbidden behaviour: `R(n) ⊆ F`, the LTL₃ bad-prefix condition.
The check is exact whenever the product of the per-dimension reachable sets
fits within |F| (F is the behaviours found so far, so this is small), and
conservatively answers "keep" otherwise — a dimension that keeps the default
TOP changes nothing, which is what makes the flag safe to switch on during
migration.

What each built-in contributes:

* **goal orderings** — a prefix commits a prefix of the permutation, so the
  reachable orderings are the committed part times the permutations of the
  rest; the prune can fire well before the goal.
* **resources** — the used-set only grows, so the reachable values are its
  supersets within the tracked universe.
* **cost** — the reachable interval is `[cost(n), max_cost]`, and only if a
  horizon was given (`CostBoundTreeSearch({'env': env, 'max_cost': 20})`).
  Cost prunes late by its nature: the whole tail interval must be forbidden
  first, and BFS discovers behaviours in increasing cost order, so the tail
  rarely saturates. That is a property of the dimension, not a bug to
  engineer around.

## The forbidden-behaviour heuristic h_B

The prune asks a Boolean question; the heuristic asks it quantitatively over
the same machinery ([`bss/forbidden_space.py`](../behaviour_planning_ltl/bss/forbidden_space.py)):

* `heuristic='coverage'` — `h_B(n) = |R(n) ∩ F| / |R(n)|`, the forbidden
  fraction of the reachable values. `h_B = 1` recovers the hard prune
  exactly: one construction with a threshold, not two mechanisms.
* `heuristic='attract'` (BFWS default) — distance to the nearest **unfilled
  cell**: the smallest per-dimension distance sum to a behaviour-value
  combination not yet in F. Attraction names a target; repulsion from
  filled cells would push the search into unexplored regions containing no
  plans at all. This is why the classic negative result about encoding
  *plans* in heuristics does not transfer: plan space is unenumerable, so
  distance-to-found-plans is flat almost everywhere; behaviour space is
  enumerable and can be targeted.

h_B is flat at k=1 (nothing forbidden yet, no unfilled cell known) and flat
again once most cells are filled; it is informative in the mid-range. **The
hard prune stays underneath in every configuration** — it is what makes
"search returned empty ⇒ no new behaviour is reachable" a proof, and what
terminates the outer forbid loop; a heuristic would degrade that to "did not
find one in time".

## `search='bfws'`: novelty as a sort key

IW uses novelty as a *filter*: states failing the test are discarded, the
survivors sit in a FIFO with no preference among them, and IW(k) is
incomplete for fixed k. BFWS
([`bss/tree_search_planners/bfws_planner.py`](../behaviour_planning_ltl/bss/tree_search_planners/bfws_planner.py))
uses novelty as a *sort key* in a best-first search, so nothing is discarded
and completeness holds for any width. Nodes are ordered by

```
⟨ w_(#g, cell) ,  #g ,  h_B ⟩
```

* **w** — novelty *relative to a partition* of the state space, the pair
  (#unachieved goals, behaviour cell). Each partition carries its own
  novelty budget, so exploration renews as the search progresses instead of
  stalling once globally-novel atoms run out. The partition is on the
  *cell*, not on binned h_B: two nodes heading for different unfilled cells
  must not share a budget merely because they are equidistant from their
  targets.
* **#g** — unachieved goal count (from a dimension's
  `unachieved_goal_count`, e.g. the goal-ordering dimension). It is monotone
  toward the goal; h_B is orthogonal to goal progress and cannot substitute
  for it. For simulators exposing only `is_goal`, this coordinate is
  constant and the order degrades to ⟨w_cell, h_B⟩ — that is a missing goal
  signal, not h_B replacing it.
* **h_B** — breaking ties among nodes equally close to a goal.

BFWS always uses the correct novelty test (an atom unseen within the
partition), never the legacy rule. Watch the failure modes: the partition
count is |#g| × |cells|, and fine cells make nearly every node look novel
until w stops discriminating — start coarse (the built-ins expose coarse
cells: committed ordering, used-set; cost contributes none) and refine only
if the search collapses onto one behaviour. And over-weighting h_B steers
into behaviourally novel but plan-free regions: fewer plans found, therefore
*less* diversity — which is why `statistics()` reports **plans found per
budget**, not only behaviours per plan.

## The corrected novelty rule (IW)

`novelty_rule='standard'` replaces the legacy test (prune successors adding
fewer than `i` new literals — under which larger `i` searches *less*; see
[Troubleshooting](05-troubleshooting.md#cause-the-iw-novelty-rule-is-inverted))
with the standard one: a state is novel at width `i` iff it contains an
`i`-tuple of literals unseen so far. The deepening loop becomes 1, 2, then
one unfiltered (complete) BFS round — each pass admits strictly more states,
so widening actually widens, and `PDDLEnvGripper-v0` returns plans
(`tests/test_pddlgym_integration.py`). The default stays `'legacy'`
deliberately: the published numbers used it, and
[`tests/test_known_issues.py`](../tests/test_known_issues.py) pins that
default with a strict xfail.

## Measuring: statistics() and the benchmark harness

`planner.statistics()` reports, alongside the existing
`BehaviourDiversityCount`: `expansions` (env.successors() calls),
`expansions_per_behaviour` (simulator calls per behaviour found) and
`plans_per_1000_expansions` (plans found per search budget). The
[`benchmarks/`](../benchmarks) directory holds **ltlbench**, an
aspbench-style harness (experiment directories, slurm job arrays, a
coverage + diversity report) whose default experiment benchmarks exactly the
configurations on this page against the published defaults.
