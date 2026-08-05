# ltlbench — benchmark harness for pyBehaviourPlanningLTL

Runs the FBI planner configurations of this repository over its simulator
benchmarks, one slurm job per (planner, task) pair, and turns the results into
a coverage-and-diversity table. It is the same harness shape as
[ASPPlanners' aspbench](https://github.com/MFaisalZaki/ASPPlanners): the same
experiment layout, the same sandbox conventions, the same accounting rules —
adapted to a planner whose unit of quality is *behaviours found*, not plans
solved.

The whole thing is one script away:

```bash
cd benchmarks
./setup_benchmark.sh          # asks for the limits, then does everything
```

That creates a virtualenv, installs the planner and this harness into it,
writes an experiment with the limits you gave, and generates the slurm job
arrays. It ends by printing the `sbatch` command that starts the sweep.
Everything it asks for also has a flag, so a scripted run is the same script:

```bash
./setup_benchmark.sh --time-limit 30m --memory-limit 8GB \
                     --tracks "pddlgym toy" --max-instances 3 \
                     --partition compute --yes
```

## What a task is

A task is an (environment, problem index) pair. Tasks come in **tracks**, which
say what a compute node needs installed:

| track | needs | environments |
|---|---|---|
| `toy` | nothing beyond the core install | the harness's own simulators (`toy-graph`, `toy-three-route`, `toy-revisit`, `toy-pass-through`) |
| `pddlgym` | the `pddlgym` extra + Planiverse wrappers | Baking, Blocks, Depot, Doors, Gripper, Easygripper, Hiking, Meetpass, Minecraft, Travel |
| `planiverse` | Planiverse's full stack | `puzznic`, `nasim`, `pandemic`, `mfgrl`, `urban_planning` |

The pddlgym instance counts are a static catalogue so `generate` runs anywhere;
`ltlbench discover --probe` imports pddlgym and uses the real problem counts
instead. A task whose track's dependencies are missing on the node comes back
as an `UNSUPPORTED` row — out of scope there, not a crash. The `toy` track
exists for the same reason aspbench sweeps its own PDDL fixtures: a sweep that
finishes in seconds and exercises every stage with nothing installed.

## The stages

```
ltlbench init      → an experiment directory (limits + planner configurations)
ltlbench discover  → what tasks the catalogue holds
ltlbench generate  → one run command per (planner, task), plus slurm arrays
ltlbench solve     → run ONE pair under its limits, dump a JSON result   (slurm calls this)
ltlbench analyze   → results.csv + a coverage/diversity report
ltlbench report    → paper-ready tables (text + booktabs LaTeX)
```

Everything except `solve` is stdlib-only, so a sweep can be generated on a
laptop and only the compute nodes carry the planner.

## Experiment configuration

An experiment is a directory, the same shape aspbench uses:

```
experiment/
├── exp-details.json        limits + task selection
└── planners/
    ├── fbi-ltl.json
    ├── fbi-ltl-naive.json
    ├── fbi-ltl-dfa.json
    └── fbi-ltl-bfws.json
```

```jsonc
// planners/fbi-ltl-bfws.json
{
    "planner-tag": "fbi-ltl-bfws",       // names the result directory and the CSV column
    "planner": "fbi-ltl",                // 'fbi-ltl' or 'fbi-ltl-naive' (the top-k baseline)
    "k": 5,                              // plans requested per task
    "search-config": {                   // SearchConfig(**...) verbatim — every flag in
        "search": "bfws",                // docs/06-search-configuration.md is benchmarkable
        "behaviour_monitor": "dfa",
        "heuristic": "attract",
        "fill_cells_per_search": true
    },
    "tracks": ["pddlgym"]                // optional: restrict this planner to some tracks
}
```

**Every `.json` in `planners/` is benchmarked.** Nothing filters the set — to
leave a planner out, delete its file. An absent `search-config` means the
published defaults, which is what the `fbi-ltl` starter pins. The
`resources-dimension` key (default `false`) additionally builds the
`ResourcesTreeSearch` dimension for the environments with a resource map
(Depot's trucks, Gripper's grippers, ...); it is off by default because the
paper's pddlgym runs used goal-ordering + cost.

The dimensions themselves are decided by the task's environment, exactly as in
`paper_experiments/run-benchmark.py`: goal-predicate ordering + cost for
pddlgym, the domain-specific dimensions for the planiverse specials, the route
dimension for the toys.

## Sandbox layout

```
sandbox/
├── tasks.json                  the resolved task list (what "attempted" means)
├── cmds/<planner>.txt          one ltlbench-solve command per line
├── slurm/ltlbench-<planner>.sbatch    job array, one index per line of that file
├── slurm/submit_all.sh
├── run_local.sh                the same commands through xargs -P, no scheduler
├── results/<planner>/<task>.json
├── errors/                     tracebacks of crashed tasks
└── analysis/                   results.csv, summary.txt, summary.json
```

## What a run records

Each result JSON carries the task and planner identity, the limits it ran
under, per-stage timings, peak memory, every plan with its behaviour formula
and whether it **replays to the goal on the simulator**, the diversity scores
(the behaviour count and the paper's `BehaviourDiversityCount`), the
search-effort metrics (simulator calls, calls per behaviour, plans per 1k-call
budget), and a status:

| status | meaning |
|---|---|
| `SOLVED` | at least one plan came back |
| `NOPLANS` | the search exhausted the space and found nothing — a legitimate answer (docs/05), not a failure |
| `TIMEOUT` / `MEMOUT` | the task's own limit fired; plans found before it are still recorded |
| `UNSUPPORTED` | the track's dependencies are not installed on this node |
| `ERROR` | it crashed; the traceback is in `errors/` |
| `KILLED` | the scheduler killed the job before it could report |
| `MISSING` | the pair never produced a result at all |

Deliberate choices behind those, all inherited from aspbench:

* **Limits are enforced twice.** The runner arms its own alarm and
  address-space limit, and slurm gets those limits *plus* headroom, so a task
  that runs out of time comes back as a `TIMEOUT` row rather than a missing
  file. Better still, the planner's `solver_timeout` sits slightly inside the
  runner's alarm, so a timed-out task records **the plans found so far**
  (they survive on `planner.plan_set`).
* **Coverage counts validated plans only.** Every plan is replayed on the
  simulator and checked against the goal; a plan that fails replay is a bug and
  `analyze` lists it separately instead of adding it to a coverage number.
* **`MISSING` is counted.** `tasks.json` says what was attempted, so a
  percentage is never computed over a quietly smaller denominator.

## Reading the analysis

```bash
ltlbench analyze --sandbox-dir sandbox --per-domain
```

prints (and writes to `analysis/`) coverage per planner, the outcome breakdown,
and the diversity columns the planner is actually about:

* **behaviours** and **beh/task** — distinct behaviours over covered tasks;
* **calls/beh** — simulator calls per behaviour found: what a behaviour costs;
* **plans/1k** — plans found per 1000 simulator calls: what a search budget
  buys. Watch this one when comparing h_B configurations — a heuristic that
  chases behavioural novelty into plan-free regions shows up here first.

When more than one planner ran, a head-to-head section restricts the diversity
comparison to the tasks *every* planner covered — a task one planner missed
contributes no behaviours, so comparing over different task sets would reward
low coverage.

`ltlbench report` writes the same numbers as booktabs LaTeX (`coverage.tex`,
`diversity.tex`) plus `report.json` for scripting. Figures were not ported from
aspbench; `results.csv` holds everything a plotting script needs.

## Resuming and iterating

`generate --skip-existing` drops the pairs that already have a result, so after
a partial sweep (or after adding a planner configuration) you regenerate and
submit again without redoing finished work.

## Smoke test

The toy track is the smoke test — no scheduler, no pddlgym, finishes in
seconds:

```bash
ltlbench generate --exp-dir exp-configurations/default --sandbox-dir /tmp/smoke \
    --tracks toy --venv-dir venv
bash /tmp/smoke/run_local.sh 4
ltlbench analyze --sandbox-dir /tmp/smoke
```

The repository's core test suite runs the same flow in-process
(`tests/test_benchmark_harness.py`).
