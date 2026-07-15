# 5. Troubleshooting & known issues

Every failure documented here was reproduced against this repository on Python 3.12. If you hit one
of these, it is the code, not your setup.

## Installation

### `pip install .` fails on `pyrosm` / `pyrobuf`

```
AttributeError: 'PyrobufDistribution' object has no attribute 'dry_run'
ERROR: Failed to build 'pyrosm' when installing build dependencies for pyrosm
```

`pyproject.toml` declares `pyrosm ^0.6.2`, whose build requires `pyrobuf`, which uses a setuptools
API removed in setuptools ≥ 72 — and the same file pins `setuptools ^74.1.1`. The two requirements
are mutually incompatible.

**`pyrosm` is never imported anywhere in this repository.** Neither are the declared `lark` and
`click`. Install with `--no-deps` and supply the real dependencies yourself:

```bash
pip install tqdm flloat numpy pddlgym pylogics
pip install --no-deps "git+https://github.com/MFaisalZaki/Planiverse.git"
pip install --no-deps .
```

The library itself imports only `flloat` and `tqdm` from third parties; PDDLGym environments add
`pddlgym`, and the wrappers come from Planiverse.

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

That script does not exist; earlier READMEs pointed at it. The real scripts are
`init-benchmark.sh <slurm-partition>` and `init-benchmark-conda.sh <slurm-partition>`. Both target a
SLURM cluster and both run a plain `pip install .`, so both hit the `pyrosm` failure above on Python
3.12. For local use, follow the recipe in the [README](../README.md#installation) instead.

### `pybehaviourplanning_domain_models: No module named 'behaviour_planning'`

The console script declared in `pyproject.toml` points at
`behaviour_planning.over_domain_models.smt.fbi.cmd.bplanningcli:main` — a module belonging to a
sibling SMT project that this package does not ship. **There is no working CLI here**; use the Python
API ([Getting started](01-getting-started.md)) or `paper_experiments/run-benchmark.py`.

### Gym / NumPy 2.0 warnings on import

```
Gym has been unmaintained since 2022 and does not support NumPy 2.0 amongst other critical functionality.
```

Harmless noise from `pddlgym`'s dependency on the retired `gym` package. Silence it:

```python
import warnings; warnings.filterwarnings("ignore")
```

## No plans found, or an empty-formula crash

The most confusing failure. The traceback ends in an LTLf parse error, with a `KeyError: '$END'`
chained in the middle:

```
KeyError: '$END'
During handling of the above exception, another exception occurred:
  ...
  File ".../flloat/parser/ltlf.py", line 181, in __call__
    tree = self._parser.parse(text)
lark.exceptions.UnexpectedToken: Unexpected token Token('$END', '') at line 1, column 1.
```

**This means zero plans were found, not that your LTL is malformed.** `$END` is the parser hitting
end-of-input immediately — it was handed an empty string. When the behaviour loop finds
nothing, `plan_set` is empty, so the top-k pass joins an empty list of plan formulae into `""` and
hands the empty string to the LTLf parser
([`behaviour_space.py`](../behaviour_planning_ltl/bss/behaviour_space.py#L30-L32)). The parse error is
a symptom; the real question is why the search found nothing.

### Cause: the IW novelty rule is inverted

[`iw_planner.py:77`](../behaviour_planning_ltl/bss/tree_search_planners/iw_planner.py#L77) — carrying
the author's own `I need to check this with the authors` note:

```python
if len(frozenset(successor_state.literals) - literals_history) < i:
    continue   # prune
```

A successor is pruned unless it contributes at least `i` literals not seen anywhere along the path.
So **larger `i` prunes more**, while [`search`](../behaviour_planning_ltl/bss/tree_search_planners/iw_planner.py#L28-L37)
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
literal, so every solution path is cut. The planner returns nothing and then raises the empty-formula
parse error above.

**Workarounds:**

- **Choose a domain that fits the rule.** Verified working: `PDDLEnvBaking-v0`, `PDDLEnvBlocks-v0`,
  `PDDLEnvMeetpass-v0`, `PDDLEnvDepot-v0`, `PDDLEnvHiking-v0`, `PDDLEnvMinecraft-v0`, the
  `PDDLEnvNavigation*` family. Domains needing state-revisiting (Gripper) do not work.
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

## Timeouts and memory limits do nothing

`ForbiddenBehaviorLTLPlanner` sets `solver_timeout = 1800` and `solver_memorylimit = 16`, and passes
them to `BehaviorSpaceLTL.check(assumptions, num_behaviours, timeout, memorylimit)` — which
**accepts both parameters and never uses them**. Nothing in the search consults a clock or a memory
budget.

A hard problem will therefore run until the process is killed from outside. Enforce limits yourself:
SLURM (`--time`, `--mem`, as the paper harness does), `ulimit`, or a `signal.alarm` around `plan()`.

## The same task produces different behaviour strings on different runs

Running an identical resources task twice can record formulae that differ only in atom order:

```
FG(!used_truck0_truck & used_truck1_truck & plan_found_rts)   # PYTHONHASHSEED=0
FG(used_truck1_truck & !used_truck0_truck & plan_found_rts)   # PYTHONHASHSEED=1
```

[`ResourcesTreeSearch`](../behaviour_planning_ltl/bss/features/resources.py) stores its atom names in
a `set` and iterates it to build the conjunction, and Python's set order for strings depends on the
per-process hash seed.

The two formulae are logically equivalent, and **counts within a single run are correct** — the order
is stable for the lifetime of a process, so behaviours still compare and deduplicate properly. What
breaks is *across* runs: behaviours are recorded and compared as plain strings, so results files are
not byte-reproducible and behaviour strings cannot be matched between runs or machines.

Workarounds: set `PYTHONHASHSEED=0` when running experiments you intend to compare, compare parsed
atom *sets* rather than raw strings, or sort the atoms in `extract_behaviour_ltl`. The same care
applies to any custom dimension — iterate a sorted list, not a set.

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

Note also that `run-benchmark.py`'s `__main__` runs each task **twice** — once via a direct
`solve(args)` (an uncommented debugging line) and once under `cProfile` — so the results file is
written twice. The `analyser.py` helper `remove_wrong_duplicates` exists to clean up after exactly
this.

## Reporting something else

Include the environment, the dimensions, `k`, and the full traceback. If the search returns nothing,
first confirm with the plain-BFS snippet above whether a goal is reachable at all — that separates
"the IW rule pruned it" from "this problem is genuinely unsolvable".
