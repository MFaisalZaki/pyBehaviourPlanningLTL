# 2. Behaviour dimensions

A **dimension** answers one question: *what makes two plans meaningfully different?* Dimensions are
the only thing that decides whether the planner considers two plans the same, so choosing them is the
main modelling decision you make.

This tutorial covers the three built-in dimensions and how a behaviour formula is assembled. To write
your own, see [Custom simulators & dimensions](03-custom-simulators.md).

## The three built-in dimensions

| Dimension | Behaviour is determined by | Needs |
|-----------|---------------------------|-------|
| [`CostBoundTreeSearch`](../behaviour_planning_ltl/bss/features/cost_bound.py) | Plan length (number of actions) | `{'env': env}` |
| [`GoalPredicatesOrderingTreeSearch`](../behaviour_planning_ltl/bss/features/goal_predicate_ordering.py) | Order goal predicates are first achieved | `{'env': env}`, a PDDLGym env |
| [`ResourcesTreeSearch`](../behaviour_planning_ltl/bss/features/resources.py) | Which resources the plan uses | `{'env': env, 'resourceslist': [...]}` |

Every dimension is constructed with a dict, always containing `env`.

### CostBoundTreeSearch

Two plans differ if they have different lengths. Emits `FG(cost_is_<n> & plan_found_cdts)`.

```python
CostBoundTreeSearch({"env": env})
# -> FG(cost_is_5 & plan_found_cdts)
```

Cheap and always applicable, but coarse: every plan of the same length collapses into one behaviour.
Rarely enough on its own.

### GoalPredicatesOrderingTreeSearch

Two plans differ if they achieve goal predicates in a different order. For each consecutive pair in
the observed order it emits `(!b U a)` — "`b` does not hold until `a` does".

```python
GoalPredicatesOrderingTreeSearch({"env": env})
# -> (!seen_on_c_block_b_block U seen_on_b_block_a_block) & (!seen_on_d_block_c_block U seen_on_c_block_b_block)
```

Emits `true` when there is nothing to order (a single-goal problem, as in Baking) — a formula that
constrains nothing, so the dimension contributes no diversity there.

> [!NOTE]
> This dimension reaches into PDDLGym internals (`env.envobj.env.problems`) to read goal predicates,
> so it only works with `PDDLGymEnv`. For your own simulator, write a dimension that reads your goals
> directly.

### ResourcesTreeSearch

Two plans differ if they use different resources — the dimension that best matches the intuition of
"a genuinely different way to solve this". You pass the objects to track; it reports which ones were
touched by any action.

```python
init_state, _ = env.reset()
trucks = [o for o in init_state.objects if str(o) in ("truck0:truck", "truck1:truck")]

ResourcesTreeSearch({"env": env, "resourceslist": trucks})
```

On `PDDLEnvDepot-v0` with `k=2`:

```
FG(!used_truck0_truck & used_truck1_truck & plan_found_rts) & FG(cost_is_10 & plan_found_cdts)
FG(used_truck0_truck  & used_truck1_truck & plan_found_rts) & FG(cost_is_11 & plan_found_cdts)
```

One plan uses only `truck1`; the other uses both. That is a distinction a plain top-k planner would
likely miss.

Resources are matched against `action.variables`, so entries in `resourceslist` must be the
environment's own object instances (from `env.reset()`), not strings.
`paper_experiments/run-benchmark.py` hardcodes the per-domain object lists used in the paper.

## How a behaviour is assembled

Understanding this makes custom dimensions much easier to write.

**Per step**, [`BehaviorSpaceLTL`](../behaviour_planning_ltl/bss/behaviour_space.py) calls every
dimension's `extract_ltl(t, action_trace, state)`, which returns a `{atom: bool}` dict. All the dicts
are **merged into one**, and an atom per executed action (`action_<name><index>`) is added:

```python
{"cost_is_2": True, "plan_found_cdts": True, "visited_b1": True, "action_move_b1_0": True, ...}
```

The per-step dicts form the `ltl_trace`.

**At the end**, each dimension's `extract_behaviour_ltl(action_trace, ltl_trace)` turns that trace
into one formula, and the planner joins them with ` & `.

> [!IMPORTANT]
> Each `ltl_trace` entry is the **merged** dict — it holds every other dimension's atoms *and* the
> `action_*` atoms, not just yours. Always select the atoms your dimension owns. The built-ins do
> this by prefix, e.g. `filter(lambda k: self.cost_is_str_prefix in k, ltl_trace[-1].keys())`. Using
> all keys silently leaks the whole state into your formula.

Two naming rules the framework imposes:

- **Atoms must be valid LTLf identifiers** — lowercase letters, digits, underscores. Values get
  sanitised into names, which is why cost appears as the atom `cost_is_5` rather than a number, and
  why floats become `infection_factor_0_5`. Atoms are propositions; there is no arithmetic.
- **`self.plan_found_str`** is derived from the uppercase letters of the name you pass to `super().__init__`.
  `"CostDimensionTreeSearch"` → `plan_found_cdts`. Two dimensions whose uppercase letters coincide
  will collide on this atom, so pick names whose capitals are distinct.

## Combining dimensions

Dimensions compose by conjunction: two plans are the same behaviour only if they agree on **every**
dimension. More dimensions therefore means finer distinctions and more plans.

```python
dimensions = [
    ResourcesTreeSearch({"env": env, "resourceslist": trucks}),
    GoalPredicatesOrderingTreeSearch({"env": env}),
    CostBoundTreeSearch({"env": env}),
]
```

If you get fewer plans than you asked for, the dimensions are too coarse — add one that separates the
cases you care about. Each dimension also costs search time, since its atoms are recomputed at every
step.

## The behaviour-value protocol

Beyond the two required methods, a dimension can implement five **optional**
ones that expose its behaviour as a *value* (an int cost, a tuple ordering, a
frozenset of resources) rather than only a formula string. The defaults on
[`base.py`](../behaviour_planning_ltl/bss/features/base.py) make a dimension
opaque — TOP / unknown — which keeps every pruning decision and heuristic
sound while a dimension is being migrated; implement them to unlock the
opt-in machinery in [Search configurations](06-search-configurations.md).

| Method | Returns | Unlocks |
|--------|---------|---------|
| `extract_behaviour_value(action_trace, ltl_trace)` | the value of a complete plan | the forbidden set as value tuples |
| `reachable_values(prefix, limit)` | ≤ `limit` values any completion of `prefix` can reach, or `None` for TOP | the `early_prune` R(n) ⊆ F check and `h_B` coverage |
| `distance_to_value(prefix, value)` | estimated steps before the value is reachable (`math.inf`: never) | the attraction heuristic |
| `cell_of(prefix)` | this dimension's coordinate of the behaviour-cell partition | BFWS novelty partitioning |
| `unachieved_goal_count(state)` | goal predicates not yet holding | BFWS's #g ordering |

`prefix` is a dict with `action_trace`, `ltl_trace` and `state` (the last
state); read what you need. Two contracts matter: `reachable_values` must
**over-approximate** (any superset is sound; tighter prunes earlier), and
`cell_of` should stay **coarse** (the built-in cost dimension deliberately
contributes nothing — a per-depth cell would make every node look novel).
The built-ins are worked examples of all five.

## The naive baseline

Passing an empty list disables behaviour reasoning entirely:

```python
ForbiddenBehaviorLTLPlanner(env, []).plan(3)
```

Every plan then gets the behaviour `false` (an empty formula, replaced by `"false"`), so nothing is
forbidden and the planner degenerates into plain top-k. This is the `fbi-ltl-naive` baseline the
paper compares against — the point of the comparison is that top-k finds plans with fewer distinct
behaviours than FBI does for the same `k`.

## Next

- [Custom simulators & dimensions](03-custom-simulators.md) — write your own dimension.
- [Reproducing the paper experiments](04-paper-experiments.md) — the domain-specific dimensions.
