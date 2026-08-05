# 6. Search configuration: the flags behind the published planner

Everything the planner does beyond the published FBI_LTL loop sits behind a flag on
[`SearchConfiguration`](../behaviour_planning_ltl/bss/search_configuration.py), and every
default reproduces the published behaviour exactly — a default-constructed configuration
IS the paper's planner, and the test suite pins that. Flip flags one at a time to adopt
(or ablate) each change:

```python
from behaviour_planning_ltl.bss.search_configuration import SearchConfiguration
from behaviour_planning_ltl.fbi.planner import ForbiddenBehaviorLTLPlanner

config = SearchConfiguration(
    monitor="dfa",                        # compile behaviours once, monitor per step
    closed_list="literals-and-monitor",   # the S x Q closed list
    prune_early=True,                     # the sound LTL3-style cut
    search="bfws",                        # best-first width search over <w, #g, h_B>
    heuristic="hb-attract",               # h_B: distance to the nearest unfilled cell
)
planner = ForbiddenBehaviorLTLPlanner(env, dimensions, config=config)
```

## monitor: "trace" (default) | "dfa"

The published pruning check re-evaluates every forbidden LTLf formula over the whole
prefix at every node — O(|prefix|) per node, no reusable state. `"dfa"` compiles each
formula once ([`bss/ltlf_monitor.py`](../behaviour_planning_ltl/bss/ltlf_monitor.py):
LTLf progression over flloat ASTs, no MONA, no new dependency) and carries one integer
per formula on each node; the check becomes a table lookup, run *before* the novelty
test since it is now the cheaper and the sound one. Monitor acceptance equals
`formula.truth(prefix)` — brute-forced by tests over every dimension formula shape — so
this flag changes cost, never output.

Compilation also classifies states in one backward pass: **traps** (the formula can
never be satisfied again), **universal** states (every completion satisfies it — the
early-prune condition), and **distance to acceptance** (free as a heuristic or novelty
feature). Formulae with too many atoms fall back to memoised progression: same
acceptance, weaker classification.

## closed_list: "literals" (default) | "literals-and-monitor"

The published `visited` is keyed on `state.literals` alone, but the real search space is
S × Q: the same physical state reached via a different behaviour prefix is a different
node, and the second is currently discarded — a completeness leak in the thing the paper
measures. `"literals-and-monitor"` keys visited on `(state.literals, q)`.
`tests/test_search_configuration.py::KeyDropEnv` is the smallest environment where the
leak costs a behaviour and the pair key recovers it.

## prune_early: False (default) | True

The sound early cut: prune a node once **no completion can produce an unseen
behaviour**. Two sources, both sound:

- a monitor state that is universal — rare, because the DFA treats the atom alphabet as
  free: it cannot know cost never decreases or that `used_*` atoms are never retracted,
  so for the guarded `FG(value & plan_found_*)` formulas universality fires no earlier
  than plain acceptance;
- the dimensions' `reachable_values()` — which is exactly where those monotonicity facts
  live. Each dimension over-approximates the values any completion of the prefix can
  still produce: cost is the tail interval `[cost(n), horizon]`, resources the upward
  closure of the used-set, goal orderings the extensions of the committed first-seen
  prefix. The joint check `R(n) ⊆ F` is computed exactly (the product is enumerated only
  when it is no larger than the forbidden set), so projection-covered-but-jointly-open
  cases never prune. The base-class default is TOP — all values reachable — which is
  sound for every custom dimension and changes nothing.

Ordering commitments make this fire well before the goal (forbid two orderings sharing a
first goal and any node committing to that goal dies at depth 1). **Cost prunes late by
its nature**: with the default horizon the tail interval dwarfs any forbidden set, and
BFS finds behaviours in increasing cost order, so the tail never saturates — documented,
not engineered around.

## novelty_rule: "legacy" (default) | "classic"

The published IW rule prunes successors adding fewer than `i` new literals along their
own path, so larger `i` searches *less* while `search()` iterates `i` upward expecting
to widen, and goals needing a state revisit (Gripper) are unreachable
([troubleshooting](05-troubleshooting.md#cause-the-iw-novelty-rule-is-inverted)).
`"classic"` is the standard test — keep a state iff it contains a tuple of at most `i`
atoms never seen in this iteration — under which width genuinely widens (RevisitEnv:
`i=1` finds nothing, `i=2` finds the plan) and `PDDLEnvGripper-v0` returns plans. The
default stays legacy so the published numbers stand.

## search: "iw" (default) | "bfws", and heuristic

IW uses novelty as a *filter*: states failing the test are discarded, survivors sit in a
FIFO, and IW(k) is incomplete for fixed k. BFWS
([`bss/tree_search_planners/bfws_planner.py`](../behaviour_planning_ltl/bss/tree_search_planners/bfws_planner.py))
uses novelty as a *sort key* in a best-first search — nothing is discarded — computed
relative to the partition `(#g, behaviour cell)`, so each partition renews its own
novelty budget as goals are achieved and new cells are entered. The heap orders by

```
< w_(#g, cell),  #g,  h_B >
```

`#g` comes from a simulator-provided `unachieved_goal_count(state)`, else PDDLGym's goal
literals, else the ordering degrades to `< w_cell, h_B >` — that is "no goal signal
available", not h_B substituting for goal progress. Cells stay deliberately coarse (cost
contributes none); fine cells would make every node look novel and stop `w` from
discriminating.

`heuristic` picks the h_B term ([`bss/heuristics.py`](../behaviour_planning_ltl/bss/heuristics.py)):

- `"hb-overlap"`: `μ(R(n) ∩ F) / μ(R(n))` — how much of the reachable behaviour set is
  already forbidden. `h_B = 1` recovers the hard prune exactly; this finally gives the
  cost dimension a usable signal from the root. Repulsion, though, pushes search into
  *any* unexplored region, including plan-free ones.
- `"hb-attract"` (preferred): distance to the nearest **unfilled** behaviour cell — cost
  steps still to take, resources still to touch, goals still to witness. Attraction
  names a target; infinite distance coincides exactly with the hard prune. Flat at k=1
  (nothing forbidden) and once most cells fill — informative in the mid-range.

The hard prune stays underneath either variant: it is what makes "search returned
empty ⇒ no new behaviour is reachable" a proof and what terminates the outer loop; a
heuristic only reorders the frontier. Watch the failure mode either way: over-weighting
h_B steers into behaviourally novel but plan-free regions — fewer plans found, therefore
*less* diversity — which is why runs report plans per simulator-call budget, not only
behaviours per plan.

## What the checker actually checks (and when it fires)

The pruning semantics the flags preserve, verified against flloat and worth knowing
when writing dimensions:

- Cost and resources guard their formulas with `plan_found_*`
  (`FG(value & plan_found_*)`), which under prefix evaluation is true iff the **last**
  prefix state is a goal with a matching value. Pruning is sound but maximally late — it
  fires only at goal nodes — and it also cuts longer plans that would pass *through*
  that goal state (their behaviours differ, e.g. a higher cost; with the literals-only
  closed list some of them are recoverable from no other path).
- Goal ordering is unguarded but **monotone**: `(!b U a)` fires mid-search the moment
  the order is witnessed and stays true under every extension, so its early firing is
  sound. Conjoined with a guarded conjunct (the default stack) the joint check is
  delayed back to goal nodes.
- The hazard is a custom dimension emitting unguarded, **non-monotone** atoms: prefix
  evaluation then reads "value is v right now" as "behaviour is v" and prunes branches
  whose completions would have produced different behaviours. Guard such atoms with
  `self.plan_found_str`, or keep them monotone.

## Statistics

Every run counts its simulator work —
`ForbiddenBehaviorLTLPlanner.statistics()` returns simulator calls (successor
expansions), calls per behaviour found, prune counters, and a discovery log of
`(cumulative calls, "behaviour" | "plan")` from which plans-per-budget curves are
computed. Observation only; nothing here steers the search.

## Benchmarking the flags

[`benchmarks/`](../benchmarks/README.md) holds **ltlbench**, an aspbench-style harness
whose starter planner set is exactly the ablation above: `fbi-ltl` (published),
`fbi-ltl-naive` (top-k), `fbi-ltl-dfa` (monitors + S × Q closed list + early prune),
`fbi-ltl-bfws` (BFWS + attraction). It reports `BehaviourDiversityCount` next to its
price: simulator calls per behaviour, and plans per simulator-call budget.
