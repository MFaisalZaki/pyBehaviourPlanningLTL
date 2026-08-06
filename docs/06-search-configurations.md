# 6. Search configurations

Everything added on top of the published planner sits behind a flag on `SearchConfig`,
and **every default reproduces the published behaviour exactly** — `SearchConfig()` (or
passing no config at all) gives the same plans, in the same order, as the code the
paper's experiments ran on. `tests/test_config_compat.py` holds that line.

```python
from behaviour_planning_ltl.bss.search_config import SearchConfig
from behaviour_planning_ltl.fbi.planner import ForbiddenBehaviorLTLPlanner

config = SearchConfig(planner="bfws", heuristic="attract", reachable_prune=True)
plans = ForbiddenBehaviorLTLPlanner(env, dimensions, config=config).plan(5)
print(ForbiddenBehaviorLTLPlanner(env, dimensions, config=config).metrics_report())
```

| flag | default | other values | what it changes |
|---|---|---|---|
| `monitor` | `"trace"` | `"progression"` | how forbidden formulas are checked per node |
| `closed_list` | `"state"` | `"state_q"` | what the visited set is keyed on |
| `check_order` | `"novelty_first"` | `"behaviour_first"` | which prune runs first |
| `trap_prune` | `False` | `True` | prune states that can no longer avoid a forbidden behaviour |
| `reachable_prune` | `False` | `True` | prune when every completion's value tuple is forbidden |
| `heuristic` | `"none"` | `"coverage"`, `"attract"` | h_B ordering of the BFWS open list |
| `planner` | `"iw"` | `"bfws"` | the search algorithm |
| `novelty_rule` | `"legacy"` | `"standard"` | the IW novelty test |
| `collect` | `"single"` | `"archive"` | plans per search (BFWS only) |
| `horizon` | `None` | int | plan-length bound; gives cost a finite reachable set |

The benchmark harness (`benchmarks/`) accepts the same fields verbatim in a planner
config's `"search-config"`, so any combination is benchmarkable.
`benchmarks/exp-configurations/all-configurations/` ships the full matrix — IW over
(old/new `novelty_rule`) x (LTL/DFA `monitor`), BFWS without/with h_B, and the naive
top-k counterpart of each search — with each pair of rows a one-field diff. See
[`benchmarks/README.md`](../benchmarks/README.md#the-planner-matrix) for how to read the
columns each axis moves.

## The behaviour monitor (`monitor="progression"`)

The published check re-evaluates every forbidden formula over the whole prefix at every
node — O(|prefix|) per node, nothing reusable. `"progression"` compiles each behaviour
formula **once, when the assumption is added** (compilations are cached across the
outer loop), and carries one residual formula per behaviour on each search node —
LTLf progression, one rewrite per step. By the progression theorem the per-step accept
flag equals `truth()` on the prefix, so **pruning decisions are identical** to the
published ones; only the cost changes.

The compiler is in-house (`bss/ltl_progression.py`): `flloat.to_automaton()` routes
through sympy and takes ~18 s on a five-predicate ordering chain, and MONA-backed
tools need an external binary. flloat is still the parser and the semantics reference —
`tests/test_ltl_progression.py` cross-checks progression verdicts against
`flloat.truth()` on the formula shapes the dimensions emit.

## Closed list (`closed_list="state_q"`)

The published `visited` set is keyed on `state.literals` alone, but the real search
space is S x Q: the same physical state reached via a different behaviour prefix is a
different node, and the second is silently discarded. That loses reachable behaviours —
a completeness leak in the thing the paper measures. `"state_q"` keys visited on
`(literals, monitor residuals, dimension summaries)`. The summaries are part of the key
because an FG-shaped behaviour sits in the same "not satisfied yet" residual for two
prefixes whose action histories differ (used-resources, cost) — exactly the prefixes
the published key wrongly merges. `tests/test_config_compat.py::TestClosedListRecovery`
shows a two-behaviour problem where the published key returns one behaviour and
`"state_q"` returns both.

## What a prefix already tells you (verified before changing any pruning)

The `plan_found_*` atom emitted by the cost and resources dimensions is "the current
state satisfies `env.is_goal`", and their behaviours are `FG(values & plan_found_*)`.
In LTLf, `FG(phi)` on a finite trace means "phi at the last position", so on a prefix
these formulas fire **iff the prefix currently ends at a goal state** with matching
values:

- at non-goal prefixes they never fire — pruning is sound but maximally late;
- at a goal-ending prefix the check correctly identifies *that plan* as a duplicate but
  also prunes the node itself, discarding continuations *through* the goal that would
  have exhibited new behaviours (a cost-7 plan extending a forbidden cost-5 plan). In
  environments where goals are dead ends nothing is lost; where acting can continue
  past a goal, this is a completeness leak. It is the published semantics and is kept
  under every flag; the plans-assumption check (which prunes any node extending an
  already returned plan) already blocks most such continuations anyway.

The goal-ordering dimension emits **unguarded** `(!b U a)` chains. A witnessed U-formula
stays satisfied under every extension, so its early firing mid-branch is sound under
the planner's formula-satisfaction semantics — and it is the profitable early prune.
One caveat: two goal predicates first seen at the same step satisfy both orderings'
chains, so a tied trace is pruned by a forbidden order even though its own extracted
behaviour (deterministic tie-break) might have been new. Also published semantics,
unchanged.

## Trap-state pruning (`trap_prune=True`)

Compile-time backward reachability marks each automaton state as `inevitable` (no
rejecting state reachable: every completion, including the empty one, satisfies the
behaviour), `never` (no accepting state reachable), and with its `distance` to the
nearest accepting state. `is_doomed` prunes on `inevitable` — sound by construction
(`tests/test_ltl_progression.py` checks it against random walks on the explicit graph).

Two honest caveats. The automaton's alphabet is free — it does not know cost cannot
decrease or that used-resource atoms are never retracted — so FG-shaped behaviours are
never inevitable and the trap prune cannot fire for them; those monotonicity facts live
in `reachable_values()` (below). And for the shapes the shipped dimensions emit, the
inevitable states coincide with the already-accepting ones, so the sat-now check fires
first and `trap_prune` adds nothing measurable; it exists for custom dimensions with
richer temporal behaviours. Analysis is skipped (soundly: no pruning, no distances) for
formulas over more than 10 atoms.

## Dimension value space (`reachable_prune`, `h_B`)

A dimension's *value* is what its behaviour formula pins about a completed plan — final
cost, exact used-resource set, goal-predicate first-seen order. Each dimension may
expose, for a prefix:

```python
def reachable_values(self, prefix):
    """Over-approximation of behaviour values reachable by any completion of `prefix`.
    Default: TOP (all values). Any over-approximation is sound; tighter prunes earlier."""
```

The base class defaults to TOP, so existing custom dimensions keep working with pruning
decisions unchanged. The shipped models:

- **cost** — reachable values are the interval `[cost(n), horizon]`. Without a
  `horizon` the tail never saturates: **cost prunes late by its nature** — documented,
  not engineered around. BFS discovers behaviours in increasing cost order, so the
  forbidden set is typically a prefix of the range.
- **resources** — the used-set is inflationary, so reachable values are its supersets;
  saturation asks whether every superset is forbidden (F stores exact used-sets — each
  found behaviour pins the full assignment, negated atoms included, so exact-set
  membership is the right test rather than an antichain of an upward-closed F).
- **goal ordering** — a prefix commits the first-seen order of the predicates seen so
  far; forbidden orders live in a trie with per-node subtree counts, so "the entire
  subtree below this prefix is forbidden" fires well before the goal — the biggest win.

`reachable_prune=True` prunes on the LTL3-style bad-prefix condition R(n) ⊆ F, checked
at the **tuple** level: a single dimension's marginal being saturated is not sufficient
when several dimensions are active, so the product R_1 x ... x R_d is enumerated when
small and the check never fires otherwise (not firing is always sound).

`h_B` asks the same question quantitatively over the same machinery:

- `"coverage"`: mu(R(n) ∩ F) / mu(R(n)) — exact over the enumerable product (where
  h_B = 1 recovers the hard prune), the mean of per-dimension marginals otherwise.
- `"attract"` (preferred): steps to the nearest completion whose value tuple is
  unfilled. Attraction names a target; repulsion from filled cells pushes search into
  regions containing no plans. This is why the negative result for encoding *plans* in
  heuristics does not transfer: plan space is unenumerable, so distance-to-found-plans
  is flat almost everywhere; behaviour space is enumerable and can be targeted.

The hard prune stays underneath the heuristic: it is what makes "search returned
empty => no new behaviour is reachable" a proof, and what terminates the outer loop.
Expect h_B to be flat at k=1 (nothing forbidden) and again once most cells fill; it is
informative in the mid-range.

## BFWS (`planner="bfws"`)

IW uses novelty as a *filter* — states failing the test are discarded, survivors sit in
a FIFO, and IW(k) is incomplete for fixed k. BFWS uses novelty as a *sort key* in
best-first search, so nothing is discarded and completeness holds for any width. The
open-list key is

```
< w_(#g, cell) , #g , h_B >
```

- **w** — 1 if the state contains an atom unseen *within its partition*, else 2.
  Novelty is computed relative to the partition `(#g, behaviour cell)`, so each
  partition carries its own novelty budget and exploration renews as the search
  progresses. The cell is deliberately coarse (predicates-seen count, used-resource
  count; cost contributes nothing): fine cells give nearly every node its own budget
  and w stops discriminating. Start coarse; refine only if search collapses onto one
  behaviour.
- **#g** — unachieved goal count, from `env.unachieved_goals(state)` if the simulator
  provides it, else from a goal-ordering dimension, else absent. It is monotone toward
  the goal; h_B is orthogonal to goal progress and cannot substitute for it.
- **h_B** — the configured heuristic, breaking ties among nodes equally close to a goal.

When no goal signal exists (the non-PDDL Planiverse environments exposing only
`is_goal`), the key degrades to `<w_cell, h_B>` — that is "no goal signal available",
not h_B replacing #g.

`collect="archive"` makes one search fill many cells: solutions are deduplicated by
value tuple and newly found behaviours are forbidden on the fly (at the value level —
the compiled formula monitor is not mutated mid-run), collapsing the outer forbid loop
into the search. In the builtin benchmark this exactly halves the searches on the
three-route problem and dominates any within-iteration ordering gain. Its
discrimination is limited to dimensions with value models — dimensions without one
contribute `None` to the tuple.

Failure modes to watch (and how to see them): over-weighting h_B steers into
behaviourally novel but plan-free regions — fewer plans found, therefore *less*
diversity. That is why `metrics_report()` reports **plans found per simulator-call
budget** and simulator calls per behaviour alongside `BehaviourDiversityCount`, and the
benchmark records both per run.

## The corrected novelty rule (`novelty_rule="standard"`)

The published rule prunes successors adding fewer than `i` new literals *along their
own path*, so a step back to an already-seen state is never allowed and larger `i`
searches **less**, while `search()` iterates `i` upward expecting to widen
(docs/05-troubleshooting.md). `"standard"` implements the textbook test — a state is
novel iff it contains an atom tuple of size <= i unseen anywhere in this search — under
which `i` genuinely widens (`tests/test_bfws.py` asserts monotonicity), the width
iteration terminates as soon as a round prunes nothing, and `PDDLEnvGripper-v0`
returns plans (integration test; verified: a length-11 plan in ~5 s where the default
exhausts and returns none). The default stays `"legacy"` so the published numbers
stand; the strict xfails in `tests/test_known_issues.py` and the integration suite pin
that decision.

## Metrics

`ForbiddenBehaviorLTLPlanner.metrics_report()` returns simulator calls (successor
expansions + resets + plan replays), nodes generated, per-prune counters, searches,
behaviours found, plans found, **simulator calls per behaviour** and **plans per 1k
simulator calls**. The benchmark harness (`benchmarks/README.md`) stores them per run
and aggregates them per planner and track.
