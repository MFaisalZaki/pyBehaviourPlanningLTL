# 5. Troubleshooting & known issues

Every failure documented here was reproduced against this repository on Python 3.12. If you hit one
of these, it is the code, not your setup.

## Installation

### Installing Planiverse fails on `scipy`

```
../../meson.build:1:0: ERROR: Compiler cython cannot transpile programs.
ERROR: metadata-generation-failed  ->  scipy
```

Planiverse's optional stack (`jaxmarl`, `chex`, `flax`, `numba`, `pyboy`, `nasim`,
`pcg_benchmark`, ...) pins `scipy==1.11.1`, which predates Python 3.12 wheels and will not build on
current toolchains.

`--no-deps` avoids all of it. You still get `planiverse.simulator.wrappers.pddlgymenv.PDDLGymEnv` and
`planiverse.simulator.simulator.Simulator` — both import cleanly without the heavy stack — which is
everything the ~80 PDDLGym domains and your own simulators need. Only the non-PDDL environments
(`nasim`, `pandemic`, `mfgrl`, `puzznic`, `urban_planning`) require the full install.

### `paper_experiments/init.sh: No such file`

That script does not exist; an earlier README pointed at it. The real scripts are
`init-benchmark.sh <slurm-partition>` and `init-benchmark-conda.sh <slurm-partition>`, and they
target a SLURM cluster. For local use, follow the [README](../README.md#installation) instead.

### There is no command-line interface

`pyproject.toml` used to declare a `pybehaviourplanning_domain_models` script pointing at
`behaviour_planning.*`, a module from a sibling SMT project that this package does not ship; it has
been removed. Use the Python API ([Getting started](01-getting-started.md)) or
`paper_experiments/run-benchmark.py`.

### Gym / NumPy 2.0 warnings on import

```
Gym has been unmaintained since 2022 and does not support NumPy 2.0 amongst other critical functionality.
```

Harmless noise from `pddlgym`'s dependency on the retired `gym` package. Silence it:

```python
import warnings; warnings.filterwarnings("ignore")
```

## The planner returns no plans at all

`plan(k)` returning an empty set means the search reached no goal. (Before this was fixed, the same
situation raised `lark.exceptions.UnexpectedToken: Token('$END', '')` from the LTLf parser, because
an empty plan set was joined into an empty formula string. If you see that error, you are on an old
checkout.)

An empty result is the honest answer for a genuinely unsolvable problem. If you expected a plan, the
cause is almost always one of the next two.

### Cause: the IW novelty rule is inverted

[`__novel__` in iw_planner.py](../behaviour_planning_ltl/bss/tree_search_planners/iw_planner.py#L143),
the legacy branch:

```python
return len(frozenset(successor_literals) - literals_history) >= i   # keep
```

A successor is pruned unless it contributes at least `i` literals not seen anywhere along the path.
So **larger `i` prunes more**, while [`search`](../behaviour_planning_ltl/bss/tree_search_planners/iw_planner.py#L26)
iterates `i = 1, 2, 3, ...` expecting each round to *widen* the search. In standard Iterated Width the
relation is the opposite: increasing width admits more states. Here, if `i=1` finds nothing, no larger
`i` ever will — the loop just prunes harder until the `upperbound` of 1000 is exhausted.

Measured on `PDDLEnvGripper-v0` (problem 0), whose goal plain BFS reaches at depth 11 after 253
expansions:

| `i` | states expanded | goal |
|-----|-----------------|------|
| 1 | 76 | not found |
| 2 | 1 | not found |

Gripper needs the robot to return to a room it has already visited, and such a move adds no new
literal, so every solution path is cut and the planner returns nothing.

This rule is **deliberately left as the default**: correcting it changes which plans are found and
moves the numbers in the published paper. The corrected test now exists behind a flag —

```python
from behaviour_planning_ltl.bss.search_config import SearchConfig
ForbiddenBehaviorLTLPlanner(env, dims, config=SearchConfig(novelty_rule='standard'))
```

— under which a state is novel at width `i` iff it contains an `i`-tuple of literals unseen so far,
the deepening loop becomes 1, 2, then one unfiltered (complete) BFS round, and Gripper returns plans
(the revisit move carries an unseen *pair* of literals at width 2). See
[Search configurations](06-search-configurations.md). The **default remains the legacy rule**, and
[`tests/test_known_issues.py`](../tests/test_known_issues.py) pins that default as a strict `xfail`,
so the day the default changes, the suite says so.

**Workarounds:**

- **Opt into the corrected rule** with `SearchConfig(novelty_rule='standard')`, accepting that the
  plans found may differ from the published runs.
- **Choose a domain that fits the rule.** Verified working: `PDDLEnvBaking-v0`, `PDDLEnvBlocks-v0`,
  `PDDLEnvMeetpass-v0`, `PDDLEnvDepot-v0`, `PDDLEnvHiking-v0`, `PDDLEnvMinecraft-v0`, the
  `PDDLEnvNavigation*` family. Domains needing state-revisiting (Gripper) do not work under the
  default rule.
- **Design monotone literals** in your own simulator, so progress always adds a *new* atom — the
  `visited_*` pattern in [Custom simulators](03-custom-simulators.md). This is the single most common
  reason a custom environment returns nothing.
- **Check with plain BFS first.** If BFS cannot reach a goal, the planner never will:

  ```python
  from collections import deque
  s, _ = env.reset()
  q, seen = deque([(s, [])]), {s.literals}
  while q:
      st, acts = q.popleft()
      if env.is_goal(st):
          print("goal at depth", len(acts)); break
      for a, ns in env.successors(st):
          if ns.literals in seen: continue
          seen.add(ns.literals); q.append((ns, acts + [a]))
  ```

### Cause: a goal state marked terminal

`is_terminal` is checked on successors *before* they are queued, so a goal state that reports
`is_terminal == True` is discarded before it can ever be recognised as a goal. Return `False` for
goal states; `PDDLGymEnv` always returns `False`.

## Fewer than `k` plans

Normal, and usually the correct answer: the problem has fewer distinct behaviours than you asked for.
`plan(k)` returns *at most* `k`. Baking with `k=3` yields 2 plans because only two behaviours exist
under cost + goal-ordering.

To get more, add a dimension that draws finer distinctions — see
[Behaviour dimensions](02-behaviour-dimensions.md). Distinguish this from the *zero* plans case
above, which is a bug rather than a fact about your problem.

## TimeoutError from plan()

`solver_timeout` (default 1800s) is the wall-clock budget for one `plan()` call, and the search
raises `TimeoutError` once it passes. Plans found before the deadline remain on `planner.plan_set`:

```python
planner = ForbiddenBehaviorLTLPlanner(env, dimensions)
planner.solver_timeout = 60      # seconds, or None to disable
try:
    plans = planner.plan(10)
except TimeoutError:
    plans = planner.plan_set     # whatever was found in time
```

In earlier versions this parameter was accepted and silently ignored, so tasks ran until something
outside killed them.

**Memory is still not bounded in-process** — there is no `solver_memorylimit` any more, because it
never did anything. Cap memory from outside with SLURM (`--mem`, as the paper harness does) or
`ulimit`.

## The same task produces different behaviour strings on different runs

Fixed for the built-in dimensions, but worth understanding if you write your own.

`ResourcesTreeSearch` used to keep its atom names in a `set` and iterate it to build the conjunction.
Python's set order for strings depends on the per-process hash seed, so identical runs recorded
formulae that differed only in atom order:

```
FG(!used_truck0_truck & used_truck1_truck & plan_found_rts)   # PYTHONHASHSEED=0
FG(used_truck1_truck & !used_truck0_truck & plan_found_rts)   # PYTHONHASHSEED=1
```

Counts within a single run were still correct — set order is stable for the life of a process — but
behaviours are recorded and compared as plain **strings**, so results files were not reproducible
across runs or machines. It now sorts the atom names.

**In your own dimensions, build formulae from a sorted list, never by iterating a set.** If you are
comparing behaviours between runs of an older checkout, either set `PYTHONHASHSEED=0` or compare
parsed atom sets rather than raw strings.

## Behaviour formulae contain atoms from other dimensions

If your custom dimension emits things like `action_move_b1_0 & cost_is_2 & ...` that you never
defined, you are reading all of `ltl_trace[-1]`. Each trace entry is **merged across every
dimension** and also carries an auto-generated `action_<name><index>` atom per executed action.
Select only the atoms your dimension owns — the built-ins filter by prefix. See
[Behaviour dimensions](02-behaviour-dimensions.md#how-a-behaviour-is-assembled).

## `ModuleNotFoundError: No module named 'env_dependent_dims'`

`run-benchmark.py` imports it as a top-level module, so run it from inside `paper_experiments/`:

```bash
cd paper_experiments
python run-benchmark.py --taskfile /abs/path/to/task.json
```

## Benchmark results appear in unexpected places

`outputdir`, `rundir`, and `errordir` from the task JSON are used as given, so relative paths resolve
against the current working directory. Use absolute paths.

Each task now runs once, under `cProfile`. Earlier versions also ran `solve(args)` directly first, so
every task executed and was written twice — which is what `analyser.py`'s `remove_wrong_duplicates`
helper was there to clean up after.

## Reporting something else

Include the environment, the dimensions, `k`, and the full traceback. If the search returns nothing,
first confirm with the plain-BFS snippet above whether a goal is reachable at all — that separates
"the IW rule pruned it" from "this problem is genuinely unsolvable".
