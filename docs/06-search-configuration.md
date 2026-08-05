# 6. Search configuration

Everything in this page is an **opt-in**. A default-constructed `SearchConfig()` reproduces the
published planner bit for bit — same plans, same behaviours, same order — and every pre-existing
test pins that. The flags exist so the machinery below can be evaluated without moving the paper's
numbers.

```python
from behaviour_planning_ltl.bss.search_config import SearchConfig
from behaviour_planning_ltl.fbi.planner import ForbiddenBehaviorLTLPlanner

config = SearchConfig(behaviour_monitor="dfa", closed_list="literals_q")
planner = ForbiddenBehaviorLTLPlanner(env, dimensions, config=config)
```

| flag | default | what it switches |
|---|---|---|
| `behaviour_monitor` | `'formula'` | `'dfa'` compiles each forbidden behaviour once and monitors it per step |
| `closed_list` | `'literals'` | `'literals_q'` closes on (state, monitor state) — the true S × Q space |
| `trap_pruning` | `False` | replace the satisfied-now cut with the sound all-completions cut |
| `value_pruning` | `False` | prune when every reachable behaviour value is already forbidden |
| `novelty_rule` | `'legacy'` | `'standard'` is the corrected IW novelty test |
| `search` | `'iw'` | `'bfws'` is best-first width search over ⟨w, #g, h_B⟩ |
| `heuristic` | `None` | `'coverage'` or `'attract'` — the h_B term for BFWS |
| `fill_cells_per_search` | `False` | let one search return several distinct behaviours |

## The DFA monitor (`behaviour_monitor='dfa'`)

The published planner re-evaluates every forbidden behaviour formula over the whole prefix at every
node — O(|prefix|) per node, producing no reusable state. The monitor compiles each behaviour
**once, when the assumption is added** (cached across the outer forbid-loop), stores the automaton
state `q` on each search node, and advances one transition per successor from the atoms the search
already produces. Behaviour pruning becomes a state-table lookup and runs **before** the novelty
test — it is both the cheaper check and the sound one.

Construction is in-house (no MONA, no external binaries): formula **progression** over flloat's
AST, with an explicit DFA built by subset construction when the formula's vocabulary is small
(≤ `dfa_max_explicit_atoms`, default 10). The explicit form additionally yields, from one backward
reachability pass at compile time:

* **trap states** — states from which every completion satisfies the behaviour;
* the **distance from `q` to the nearest accepting state**, free as a heuristic term.

Larger formulas are monitored by progression alone: same acceptance answers (differential-tested
against `flloat`'s `truth()`), amortised table lookups via transition memoisation, but no trap
states and no distances.

`flloat`'s own `to_automaton()` is not used: it enumerates the powerset alphabet through sympy and
needs ~20 s for a five-conjunct ordering formula that progression handles in microseconds.

### The closed list, and why `literals_q` exists

The published closed list is keyed on `state.literals` alone, but the real search space is
**S × Q**: the same physical state reached via a different behaviour prefix is a different node,
and the second arrival is currently discarded. That loses reachable behaviours — a completeness
leak in the very thing the paper measures. `closed_list='literals_q'` keys on
`(state.literals, q)`; `tests/test_search_configurations.py::TestClosedListKey` constructs the
minimal environment where the default key provably drops the only remaining behaviour and the
S × Q key recovers it.

### What the guard atoms actually do (verified before changing any timing)

* `cost_bound`, `resources`, and the docs' route-dimension pattern all emit
  `FG(... & plan_found_*)`, and `plan_found_*` is true only in goal states. On any prefix that does
  not end in a goal the FG-group is false, so the published prune only ever fires on prefixes
  ending in a goal state: **sound, but maximally late** — commitment is delayed until the trace
  could be a complete plan.
* `goal_predicate_ordering` is the exception: its `(!b U a)` conjuncts carry **no guard** and can
  become true mid-prefix. They are *upward-closed* (once witnessed, every extension satisfies
  them), so pruning on them is still sound — and in the standard dimension mix they are conjoined
  with a guarded FG-group anyway, which postpones the whole conjunction to goal states.
* One sharper finding: the prune discards the **subtree** of a matching prefix. `FG`-guarded
  behaviours are not monotone — a plan can pass *through* a forbidden goal state and continue to a
  goal with a different behaviour — and those continuations are silently lost. That is what
  `trap_pruning` addresses.

## Trap pruning (`trap_pruning=True`)

A trap state is one from which **every** completion (the empty one included) satisfies some
forbidden behaviour. Cutting there is sound by construction: no completion of the node can record
a new behaviour. The flag *replaces* the satisfied-now cut with the trap cut; it is not an
addition, because a trap state is necessarily already accepting — the legacy cut always fires
first and the trap test alone would never run.

Consequences, handled automatically:

* already-found plans block only their own **collection** (exact action-sequence match at a goal)
  instead of pruning at generation — the legacy subset test would cut every extension of a found
  plan and re-lose the pass-through behaviours the trap cut exists to keep;
* the outer loop can see an already-recorded behaviour again; it forbids that plan and keeps
  searching (`tests/test_search_configurations.py::TestTrapPruning` shows the recovery and the
  convergence).

**The encoded caveat:** the DFA treats the atom alphabet as free — it does not know that cost
never decreases or that a used resource is never retracted. A completion can always "walk off the
goal", so `FG(... & plan_found_*)` behaviours are never inevitable and the trap cut cannot fire
for them (the test suite pins this). Traps fire for upward-closed formulas such as pure goal
orderings. The monotonicity knowledge the DFA lacks lives in `value_pruning`.

## Value pruning and h_B (`value_pruning`, `heuristic`)

Each dimension may expose an over-approximation of the behaviour values reachable by **any
completion** of a prefix:

```python
def reachable_values(self, value_state):
    """Default: TOP (all values). Any over-approximation is sound; tighter prunes earlier."""
```

The base class defaults to TOP, so existing custom dimensions stay sound unmigrated — the value
machinery simply never acts on them. The built-ins implement the hooks:

* **`goal_predicate_ordering`** — a prefix commits a prefix of the first-seen permutation;
  reachable values are "committed + any order of the rest". Fires well before the goal.
* **`resources`** — the used-set is inflationary; reachable values are its supersets.
* **`cost_bound`** — the reachable set is `[cost(n), horizon]`. Without a horizon
  (`additional_information={'horizon': ...}`) it is `[cost(n), ∞)` and the subset prune can never
  fire. **Cost prunes late by its nature** — with behaviours discovered in increasing cost order
  the forbidden set is a prefix of the range and the tail never saturates. This is documented
  behaviour, not engineered around.

`value_pruning=True` prunes a node when R(n) ⊆ F — every completion lands on a recorded behaviour.
The check iterates F (small) against per-dimension membership tests; it never enumerates the
product. It only acts when **every** dimension implements the hooks (a wildcard position would
over-prune); behaviours any dimension cannot parse are left out of F, which under-prunes — the
sound direction.

The heuristic asks the same question quantitatively:

* `heuristic='coverage'` — `h_B = μ(R(n) ∩ F) / μ(R(n))`. `h_B = 1` with finite μ **is** the hard
  prune: one construction with a threshold, not two mechanisms. Flat at k=1 (nothing forbidden),
  flat again once most cells fill; informative in the mid-range.
* `heuristic='attract'` — `h_B = min over unfilled cells c of d(R(n), c)`, the summed
  per-dimension steps still needed to realise the nearest cell **not** in F. Attraction names a
  target; repulsion from filled cells would push the search into unexplored regions that contain
  no plans at all. (This is why the classical negative result about encoding *plans* in heuristics
  does not transfer: plan space is unenumerable, so distance-to-found-plans is flat almost
  everywhere; behaviour space is enumerable and can be targeted.)

The hard prune stays underneath either heuristic: it is what makes "search returned empty ⇒ no new
behaviour is reachable" a proof, and what terminates the outer loop. A heuristic alone degrades
that to "did not find one in time".

## The corrected novelty rule (`novelty_rule='standard'`)

The published rule ([troubleshooting](05-troubleshooting.md#cause-the-iw-novelty-rule-is-inverted))
prunes successors adding *fewer* than `i` new literals along the path, so larger `i` searches
**less** while `search()` iterates `i` upward expecting to widen. The standard rule admits a state
iff it contains a literal tuple of size ≤ `i` unseen in any state generated so far this search:
width 1 admits new atoms, width 2 additionally admits new pairs — monotone in `i`. The *revisit*
obstacle (a step back adds no new literal but does add a new literal pair) resolves at width 2.
Width iteration is capped at `standard_max_width` (default 2: tuple enumeration beyond pairs is
combinatorial) and re-runs on every outer iteration instead of being cached — forbidding
behaviours narrows the search, so the width a later iteration needs can grow.

Know the limit of the corrected filter: a **conjunctive goal** can exceed any practical width.
`PDDLEnvGripper-v0`'s first instance asks for four balls in the destination room, and plain IW —
corrected rule or not — finds nothing at width ≤ 2 (the integration suite pins this). That is the
textbook motivation for BFWS below, which carries the same corrected test as a *sort key* instead
of a filter and does return plans there.

The default stays `'legacy'` so the published numbers stand; `tests/test_known_issues.py` pins
both the default failure and the flagged fix.

## BFWS (`search='bfws'`)

IW uses novelty as a **filter**: states failing the test are discarded, the survivors sit in a
FIFO with no preference among them, and IW(k) is incomplete for fixed k. BFWS uses novelty as a
**sort key** in a best-first search — nothing is discarded, so completeness holds for any width.
The essential trick is that novelty is computed **relative to a partition** of the state space, so
each partition carries its own novelty budget and exploration renews as the search progresses
instead of stalling once globally-novel atoms run out.

The heap orders nodes by:

```
⟨ w_(#g, cell) , #g , h_B ⟩
```

* `w` — 1 if the state contains an atom unseen within its partition `(#g, cell)`, else 2. The
  partition is the **cell** (the attraction target under `heuristic='attract'`, the committed
  projection otherwise), never binned h_B: two nodes heading for different unfilled cells must not
  share a novelty budget merely because they are equidistant from their targets.
* `#g` — unachieved goal count, read from the wrapped problem's goal literals. Monotone toward
  the goal; h_B is orthogonal to goal progress and cannot substitute for it.
* `h_B` — last, breaking ties among nodes equally close to a goal.

For simulators exposing only `is_goal` (the toy environments, the non-PDDL Planiverse
environments) there is no goal-literal structure, so the key degrades to ⟨w_cell, h_B⟩ — **no goal
signal available**, not h_B replacing it.

Failure modes to watch (and why the defaults are shaped this way):

* Partition count is |#g| × |cells|. Fine cells make nearly every node look novel and `w` stops
  discriminating — so cost stays out of the cell (one budget per depth would partition per depth),
  and cells start coarse.
* Over-weighting h_B steers into behaviourally novel but plan-free regions: fewer plans found,
  therefore *less* diversity. Judge configurations by **plans found per simulator-call budget**
  (`metrics()['plans_per_1k_simulator_calls']`), not only behaviours per plan.

`fill_cells_per_search=True` lets one sweep return several distinct-behaviour plans (deduplicated
by exact behaviour cell, with the recorded behaviour string as the final arbiter in the outer
loop), collapsing much of the outer loop into the search: k plans no longer cost k rebuilds of the
same early tree.

## Metrics

`ForbiddenBehaviorLTLPlanner.metrics()` reports, alongside the existing
`BehaviourDiversityCount`:

```python
{'plans_found': ..., 'behaviours_found': ...,
 'simulator_calls': ..., 'simulator_calls_per_behaviour': ...,
 'plans_per_1k_simulator_calls': ..., 'searches': ..., 'resets': ...,
 'expanded': ..., 'generated': ..., 'novelty_pruned': ..., 'behaviour_pruned': ...,
 'wall_time_seconds': ...}
```

`simulator_calls` counts `env.successors()` / `env.simulate()` invocations made by the search and
the behaviour extraction; a dimension calling `env.simulate()` itself (as `ResourcesTreeSearch`
does) is not observable from the planner. `paper_experiments/run-benchmark.py` writes these under
`search-effort` in each result file, and accepts an optional `search-config` object in the task
JSON (absent means the published defaults).
