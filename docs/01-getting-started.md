# 1. Getting started

By the end of this tutorial you will have installed the planner, generated your first set of
behaviourally diverse plans, and be able to read the LTLf behaviour formula it attaches to each plan.

## Install

Requires Python 3.12.

```bash
python3.12 -m venv venv
source venv/bin/activate

# The planner plus the PDDLGym domains used below.
pip install '.[pddlgym]'
# Simulator wrappers. --no-deps is required: Planiverse's optional stack pins a scipy that
# will not build on Python 3.12 ([details](05-troubleshooting.md#installation)).
pip install --no-deps "git+https://github.com/MFaisalZaki/Planiverse.git"
```

For your own simulators, `pip install .` alone is enough — the planner's only third-party dependency
is `flloat`.

Check it worked:

```bash
python -c "from behaviour_planning_ltl.fbi.planner import ForbiddenBehaviorLTLPlanner; print('ok')"
```

`pddlgym` imports the unmaintained `gym` package, which prints a NumPy 2.0 warning on import. It is
noise; silence it with `warnings.filterwarnings("ignore")`.

## Your first diverse plans

The planner needs two things: an **environment** (a simulator) and a list of **behaviour dimensions**
(what makes two plans meaningfully different).

```python
import warnings; warnings.filterwarnings("ignore")

import pddlgym
from planiverse.simulator.wrappers.pddlgymenv import PDDLGymEnv

from behaviour_planning_ltl.bss.features.cost_bound import CostBoundTreeSearch
from behaviour_planning_ltl.bss.features.goal_predicate_ordering import GoalPredicatesOrderingTreeSearch
from behaviour_planning_ltl.fbi.planner import ForbiddenBehaviorLTLPlanner

# 1. Build a simulator. PDDLGymEnv adapts a PDDLGym env to the interface the planner expects.
gym_env = pddlgym.make("PDDLEnvBaking-v0")
gym_env.fix_problem_index(0)   # pick the problem instance
gym_env.env.seed(0)            # deterministic
gym_env.reset()
env = PDDLGymEnv("PDDLEnvBaking-v0", gym_env)

# 2. Choose what "different behaviour" means.
dimensions = [
    GoalPredicatesOrderingTreeSearch({"env": env}),  # order goals are achieved
    CostBoundTreeSearch({"env": env}),               # plan cost
]

# 3. Ask for k behaviourally diverse plans.
plans = ForbiddenBehaviorLTLPlanner(env, dimensions).plan(3)

for plan in sorted(plans, key=lambda p: len(p.actions)):
    print(" -> ".join(map(str, plan.actions)))
    print("  behaviour:", plan.behaviour)
```

Run the packaged version:

```bash
python examples/quickstart.py
```

Output:

```
PDDLEnvBaking-v0 (problem 0), requested k=3
returned 2 plans

[plan 0] 5 actions
  putegginpan(egg-0:ingredient,pan-0:pan) -> putflourinpan(flour-0:ingredient,pan-0:pan) -> mix(pan-0:pan) -> putpaninoven(pan-0:pan,oven-0:oven) -> bakecake(new-0:ingredient,oven-0:oven)
  behaviour: true & FG(cost_is_5 & plan_found_cdts)

[plan 1] 6 actions
  cleanpan(pan-0:pan,soap-0:soap) -> putegginpan(egg-0:ingredient,pan-0:pan) -> putflourinpan(flour-0:ingredient,pan-0:pan) -> mix(pan-0:pan) -> putpaninoven(pan-0:pan,oven-0:oven) -> bakecake(new-0:ingredient,oven-0:oven)
  behaviour: true & FG(cost_is_6 & plan_found_cdts)

behaviour diversity count: 2
```

The two plans are not near-duplicates: one bakes directly, the other washes the pan first. They are
*behaviourally* different.

### Why 2 plans when k=3?

`plan(k)` returns **at most** `k` plans. This problem has only two behaviours reachable under these
dimensions, so the planner returns two and stops. Fewer than `k` is a normal, meaningful answer:
"there is no third way to do this that these dimensions consider different."

To get more plans, add a dimension that draws finer distinctions — see
[Behaviour dimensions](02-behaviour-dimensions.md).

## Reading a behaviour formula

Each returned plan carries a `.behaviour` string: the conjunction of one LTLf formula per dimension,
joined with ` & `, in the order you listed the dimensions.

```
true & FG(cost_is_5 & plan_found_cdts)
└──┬─┘   └──────────────┬───────────────┘
   │                    └── CostBoundTreeSearch
   └── GoalPredicatesOrderingTreeSearch
```

- `FG(φ)` — "finally, globally φ": from some point on, φ holds forever. Over a finite trace this
  means *φ holds at the end*, which is how the dimensions encode "the plan finished like this".
- `cost_is_5` — the plan used 5 actions. Cost is encoded as an atom name, not a number.
- `plan_found_cdts` — a goal-reached marker. The suffix is built from the **uppercase letters** of
  the dimension's class name: `CostDimensionTreeSearch` → `C`,`D`,`T`,`S` → `plan_found_cdts`.
- `true` — the goal-ordering dimension found nothing to say here. Baking's goal is a single
  predicate, so there is no ordering between goals to distinguish. On a multi-goal problem it emits
  `(!b U a)` terms ("`b` does not hold until `a` does" — i.e. `a` was achieved first).

Compare with `PDDLEnvBlocks-v0`, where goal ordering is informative:

```
(!seen_on_c_block_b_block U seen_on_b_block_a_block) & (!seen_on_d_block_c_block U seen_on_c_block_b_block) & FG(cost_is_6 & plan_found_cdts)
```

That reads: b was stacked on a before c was stacked on b, which happened before d was stacked on c.

## Counting diversity

`BehaviourDiversityCount` reports the number of distinct behaviours in a set of plans — the metric
the paper reports.

```python
from behaviour_planning_ltl.bss.behaviour_diversity_count import BehaviourDiversityCount

counter = BehaviourDiversityCount(env, plans, dimensions)
print(counter.count())  # 2
```

It re-derives each plan's behaviour and counts unique formulae, so you can also use it to score plans
from *another* planner against your dimensions.

## Choosing an environment

Any of PDDLGym's ~80 registered domains work:

```python
import pddlgym
names = [e for e in pddlgym.gym.envs.registry.keys() if "PDDL" in e and "Test" not in e]
```

Not all of them will produce plans. Domains that require revisiting a state — `PDDLEnvGripper-v0` is
the clearest case — return an **empty** set because of the IW novelty rule. That is a known
limitation of the search, not a mistake on your part; see
[Troubleshooting](05-troubleshooting.md#the-planner-returns-no-plans-at-all). Domains verified to
work include `PDDLEnvBaking-v0`, `PDDLEnvBlocks-v0`, `PDDLEnvMeetpass-v0`, `PDDLEnvDepot-v0`,
`PDDLEnvMinecraft-v0`, and `PDDLEnvHiking-v0`.

## Next

- [Behaviour dimensions](02-behaviour-dimensions.md) — what the built-in dimensions do.
- [Custom simulators & dimensions](03-custom-simulators.md) — use your own environment.
