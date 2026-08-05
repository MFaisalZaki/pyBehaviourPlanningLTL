# 3. Custom simulators & dimensions

The point of this planner is that it needs no declarative domain model — just a simulator. This
tutorial builds one from scratch, plus a custom dimension, and plans over it.

The complete working code is [`examples/custom_simulator.py`](../examples/custom_simulator.py):

```bash
python examples/custom_simulator.py
```

## The environment interface

The planner never checks your type. It only calls these five methods, so any object providing them
works:

| Method | Returns | Used for |
|--------|---------|----------|
| `reset()` | `(state, info)` — a **2-tuple** | Starting the search; dimensions call it too |
| `successors(state)` | list of `(action, next_state)` | Expanding the search tree |
| `is_goal(state)` | `bool` | Recognising plans |
| `is_terminal(state)` | `bool` | Cutting off dead ends |
| `simulate(actions)` | list of states, initial state first | Replaying a plan to extract its behaviour |

Requirements on the objects you hand back:

- **`state.literals` must exist and be hashable.** The search stores it in a `visited` set and does
  `frozenset(state.literals)` for novelty pruning. A `frozenset` of strings is the easy choice.
- **Actions must be hashable and support `==`.** They are used as dict keys in the search tree. They
  also need a readable `__str__`: it is sanitised into the `action_*` LTLf atoms.
- **`is_terminal` must return `False` for goal states.** Terminal successors are never queued, so a
  goal marked terminal is discarded before it is ever recognised. `PDDLGymEnv` simply always returns
  `False`.

## A minimal simulator

A delivery robot reaching a depot by one of two routes:

```
start ──> a1 ──> a2 ──┐
  │                   ├──> depot
  └────> b1 ──────────┘
```

```python
class Move:
    def __init__(self, destination):
        self.destination = destination
    def __str__(self):
        return f"move({self.destination})"
    def __eq__(self, other):
        return isinstance(other, Move) and other.destination == self.destination
    def __hash__(self):
        return hash(("move", self.destination))


class State:
    def __init__(self, at, visited):
        self.at = at
        self.visited = frozenset(visited)
        # Hashable, and each move adds a new `visited_*` literal.
        self.literals = frozenset({f"at_{at}"} | {f"visited_{v}" for v in visited})


class DeliveryEnv:
    EDGES = {"start": ["a1", "b1"], "a1": ["a2"], "a2": ["depot"], "b1": ["depot"], "depot": []}
    WAYPOINTS = ["a1", "a2", "b1"]

    def reset(self):
        return State("start", {"start"}), {}

    def successors(self, state):
        return [(Move(d), State(d, state.visited | {d})) for d in self.EDGES[state.at]]

    def is_goal(self, state):
        return state.at == "depot"

    def is_terminal(self, state):
        return False

    def simulate(self, actions):
        state, _ = self.reset()
        trace = [state]
        for action in actions:
            state = State(action.destination, state.visited | {action.destination})
            trace.append(state)
        return trace
```

> [!IMPORTANT]
> Note the monotone `visited_*` literals. The IW search prunes any successor that adds **no new
> literal** to those seen along the path, so a state encoding only "where am I now" would have most
> of its moves pruned. Design your literals so progress shows up as *new* atoms. This is the single
> most common reason a custom simulator returns no plans — see
> [Troubleshooting](05-troubleshooting.md#the-planner-returns-no-plans-at-all).

`simulate` must be consistent with `successors`: it replays a plan from the initial state, and the
behaviour is extracted from the trace it returns.

## A custom dimension

Subclass `DimensionConstructorTreeSearch` and implement two methods.

```python
from behaviour_planning_ltl.bss.features.base import DimensionConstructorTreeSearch

class RouteTreeSearch(DimensionConstructorTreeSearch):
    def __init__(self, additional_information):
        super().__init__("RouteTreeSearch", additional_information)

    def extract_ltl(self, t, action_trace, states_trace):
        """Per step: state -> {atom: bool}. `states_trace` is the single current state."""
        atoms = {
            f"visited_{w}": (f"visited_{w}" in states_trace.literals)
            for w in DeliveryEnv.WAYPOINTS
        }
        atoms[self.plan_found_str] = self.env.is_goal(states_trace)
        return atoms

    def extract_behaviour_ltl(self, action_trace, ltl_trace):
        """Whole trace -> one LTLf formula: this plan's behaviour on this dimension."""
        last = ltl_trace[-1]
        mine = [f"visited_{w}" for w in DeliveryEnv.WAYPOINTS] + [self.plan_found_str]
        formula = f"FG({' & '.join(a if last[a] else f'!{a}' for a in mine)})"
        self.var_domain_values.add(formula)
        return formula
```

Things worth knowing:

- `super().__init__(name, info)` calls `info['env'].reset()` and stores `self.env`, so `env` must be
  in the dict. `self.plan_found_str` comes from the **uppercase letters** of `name`
  (`RouteTreeSearch` → `plan_found_rts`).
- `extract_ltl`'s `states_trace` parameter is a **single state**, despite the plural name.
- `ltl_trace[-1]` is merged across all dimensions and includes `action_*` atoms — hence the explicit
  `mine` list. Skipping that filter dumps every atom in the state into your formula.
- Add each formula to `self.var_domain_values`; it is the record of the behaviours this dimension
  produced.
- Atom names must be lowercase LTLf identifiers. Encode values into names (`cost_is_5`), and sanitise
  `.` and `-` into `_`.
- **Guard or stay monotone.** The forbidden-behaviour check evaluates your formula on search
  *prefixes*. Atoms guarded by `self.plan_found_str` (like the `FG(... & plan_found_*)` shape above)
  only fire at goal states — always sound. Unguarded atoms are sound only if the formula, once true
  on a prefix, stays true on every extension (like an ordering's `(!b U a)`). An unguarded formula
  over atoms that can toggle back gets branches pruned whose completions would have been genuinely
  new behaviours.
- Optionally, a dimension can implement the prefix-tracking hooks (`prefix_state_initial`,
  `prefix_state_advance`, `cell_of`, `reachable_values`) to power the opt-in early pruning, the h_B
  heuristic and BFWS partitioning — see [Search configuration](06-search-configuration.md). The
  defaults are sound no-ops, so none of this is required.

## Planning over it

```python
from behaviour_planning_ltl.bss.features.cost_bound import CostBoundTreeSearch
from behaviour_planning_ltl.fbi.planner import ForbiddenBehaviorLTLPlanner

env = DeliveryEnv()
dimensions = [RouteTreeSearch({"env": env}), CostBoundTreeSearch({"env": env})]

plans = ForbiddenBehaviorLTLPlanner(env, dimensions).plan(2)
for plan in sorted(plans, key=lambda p: len(p.actions)):
    print(" -> ".join(map(str, plan.actions)), "|", plan.behaviour)
```

Both routes, correctly separated:

```
found 2 plans / 2 behaviours

  route:     move(b1) -> move(depot)
  behaviour: FG(!visited_a1 & !visited_a2 & visited_b1 & plan_found_rts) & FG(cost_is_2 & plan_found_cdts)

  route:     move(a1) -> move(a2) -> move(depot)
  behaviour: FG(visited_a1 & visited_a2 & !visited_b1 & plan_found_rts) & FG(cost_is_3 & plan_found_cdts)
```

`CostBoundTreeSearch` works here with no changes — it only needs `env.is_goal` and the action trace,
so it is reusable across any simulator. `GoalPredicatesOrderingTreeSearch` and `ResourcesTreeSearch`
are **not**: they read PDDLGym-specific internals (`env.envobj.env.problems`, `action.variables`).

## Adapting an existing environment

For a Gym-style environment, write a thin adapter rather than changing the environment. `successors`
is the one method Gym does not give you — you need a way to enumerate actions and produce the
resulting state without permanently advancing the environment (a deepcopy of state, or
step-then-restore).

`planiverse.simulator.wrappers.pddlgymenv.PDDLGymEnv` is a compact reference implementation, and
`planiverse.simulator.simulator.Simulator` dispatches over supported environment families.

## Checklist for a new simulator

1. `reset()` returns a **2-tuple** `(state, info)`.
2. `state.literals` is hashable and grows monotonically along a solution path.
3. Actions implement `__hash__`, `__eq__`, and a readable `__str__`.
4. `is_terminal(goal_state)` is `False`.
5. `simulate(actions)` replays from the initial state and includes it.
6. Each dimension filters `ltl_trace` down to its own atoms.
7. Build atom names from a sorted list, never by iterating a `set` — set order varies per process,
   which makes behaviour strings unreproducible
   ([details](05-troubleshooting.md#the-same-task-produces-different-behaviour-strings-on-different-runs)).
8. Sanity-check with plain BFS first: if BFS cannot reach a goal, the planner never will.

## Testing your simulator

[`tests/conftest.py`](../tests/conftest.py) contains small simulators built exactly this way, and
they make a good starting point for your own. The pattern worth copying is checking the planner
against plain BFS, which tells you whether a missing plan is your model's fault or the search's:

```python
def test_my_env_is_solvable():
    assert bfs_reaches_goal(MyEnv()) is not None   # the plan exists...

def test_planner_finds_it():
    plans = ForbiddenBehaviorLTLPlanner(MyEnv(), dimensions).plan(1)
    assert len(plans) == 1                          # ...so the planner should find it
```

If the first passes and the second does not, you have hit the novelty rule, not a modelling mistake.
`tests/test_known_issues.py` has a worked example of that split.

## Next

- [Reproducing the paper experiments](04-paper-experiments.md) — more dimension examples.
- [Troubleshooting](05-troubleshooting.md) — when a custom simulator returns nothing.
- [Search configuration](06-search-configuration.md) — the opt-in search upgrades and the
  dimension hooks that feed them.
