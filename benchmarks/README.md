# ltlbench — benchmark harness for pyBehaviourPlanningLTL

Runs the FBI_LTL planner configurations over the PDDLGym (and optionally Planiverse)
task sets, one slurm job per (planner, task) pair, and turns the results into a
coverage-and-diversity report. It is the same harness shape as
[ASPPlanners' aspbench](https://github.com/MFaisalZaki/ASPPlanners/tree/main/benchmarks):
an experiment directory holds the limits and the planner set, `generate` writes one
command per pair plus the job arrays, `solve` runs exactly one pair under its limits and
dumps a JSON result, `analyze` aggregates.

The whole thing is one script away:

```bash
cd benchmarks
./setup_benchmark.sh          # asks for the time/memory limit, then does everything
```

That creates a virtualenv, installs the library and this harness into it, writes an
experiment with the limits you gave, and generates the slurm job arrays. It ends by
printing the `sbatch` command that starts the sweep. Every prompt has a matching flag:

```bash
./setup_benchmark.sh --time-limit 30m --memory-limit 8GB --max-instances 5 \
                     --partition compute --yes
```

## The five stages

```
ltlbench init      → an experiment directory (limits + planner configurations)
ltlbench discover  → what tasks a sweep would run
ltlbench generate  → one solve command per (planner, task), plus slurm arrays
ltlbench solve     → run ONE pair under its limits, dump a JSON result   (slurm calls this)
ltlbench analyze   → results.csv + a coverage-and-diversity report
```

Everything except `solve` is stdlib-only — with one honest exception: `discover
--pddlgym` imports pddlgym, because the tasks live inside that installed package rather
than in a cloned benchmark repository. Generating from a saved task list
(`--task-list tasks.json`) needs nothing at all, so a sweep can still be produced on a
laptop and only the compute nodes carry the planner.

## Where the tasks come from

| source | flag | what is taken |
|---|---|---|
| PDDLGym | `--pddlgym` | every problem index of the paper's environment set (override with `--envs`) |
| your own list | `--task-list file.json` | entries `{"suite": ..., "env": ..., "index": ...}` |

The Planiverse environments (`puzznic`, `nasim`, ...) are addressed through a task list
with `"suite": "planiverse"`; their optional dependency stack is why they are not
enumerated automatically.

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
// exp-details.json
{
    "cfgs": {
        "timelimit": "00:30:00",        // also accepts "30m" or 1800
        "memorylimit": "8GB",           // also accepts 8192 (MB)
        "slurm-time-headroom": "00:05:00",
        "slurm-memory-headroom": "1GB",
        "slurm": { "cpus-per-task": 1, "partition": null, "account": null,
                   "max-parallel-jobs": 50, "max-array-size": 1000,
                   "extra-directives": [] }
    },
    "tasks": {
        "suites": [],                   // empty: everything discovered
        "include-envs": [],             // glob patterns on the environment name
        "exclude-envs": [],
        "max-instances-per-env": 5,     // 0: no cap
        "selection": "first"            // "even" spreads across the index range
    }
}
```

```jsonc
// planners/fbi-ltl-bfws.json
{
    "planner-tag": "fbi-ltl-bfws",      // names the result directory and the CSV column
    "planner": "fbi-ltl",               // "fbi-ltl-naive" is the top-k baseline
    "k": 5,
    "dimensions": ["goal-ordering", "cost"],   // plus "resources" where objects are known
    "search-configuration": {                  // SearchConfiguration(**...) verbatim
        "search": "bfws",
        "closed_list": "literals-and-monitor",
        "prune_early": true,
        "heuristic": "hb-attract"
    }
}
```

**Every `.json` in `planners/` is benchmarked.** Nothing filters the set — to leave a
planner out, delete its file. `search-configuration` goes to the library's
`SearchConfiguration` verbatim, so an empty object is the published planner exactly, and
the starter set is precisely the ablation the flags exist for: published (`fbi-ltl`),
top-k baseline (`fbi-ltl-naive`), compiled monitors + the S×Q closed list
(`fbi-ltl-dfa`), and BFWS with the attraction heuristic (`fbi-ltl-bfws`).

The `resources` dimension needs to know which objects to track; the per-environment
lists the paper used are built into the runner (`ltlbench/runner.py`,
`DEFAULT_RESOURCE_OBJECTS`).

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

Each result JSON carries the task and planner identity, the limits it ran under,
setup/solve/total seconds, peak memory, every plan with its behaviour formula, and the
diversity metrics next to their price:

* `behaviour-diversity-count` — the paper's metric, over the returned plans;
* `simulator-calls-per-behaviour` — what a behaviour cost to find;
* `plans-per-budget` — plans found within 10/25/50/75/100% of the run's simulator
  calls. A configuration that steers into behaviourally novel but plan-free regions
  shows up here as fewer plans per budget, not as a diversity win.

| status | meaning |
|---|---|
| `SOLVED` | at least one plan came back |
| `NO_PLANS` | the search exhausted the space and found nothing — the honest answer for an unsolvable task |
| `TIMEOUT` | the limit fired; the row still carries the plans found before it |
| `MEMOUT` | the memory limit fired |
| `ERROR` | it crashed; the traceback is in `errors/` |
| `KILLED` | the scheduler killed the job before it could report |
| `MISSING` | the pair never produced a result at all |

Deliberate choices, inherited from aspbench:

* **Limits are enforced twice.** The runner arms the planner's own `solver_timeout`
  (plus a SIGALRM backstop and an address-space cap), and slurm gets the limits *plus*
  headroom, so a task that runs out of time comes back as a `TIMEOUT` row rather than a
  missing file. Uniquely here, `TIMEOUT` is not empty-handed: FBI keeps its plan set
  across the raise, and the row records the plans found so far.
* **`NO_PLANS` is not a failure.** Fewer than `k` — or zero — plans is a fact about the
  behaviour space (see docs/05-troubleshooting.md), reported as such.
* **`MISSING` is counted.** `tasks.json` says what was attempted, so a coverage
  percentage is never computed over a quietly smaller denominator.

## Running the sweep

```bash
bash sandbox/slurm/submit_all.sh              # one job array per planner
squeue -u $USER -n ltlbench                   # watch it
bash sandbox/run_local.sh 8                   # or run it locally, 8 at a time
```

## Collecting the results

```bash
ltlbench analyze --sandbox-dir sandbox --per-env
```

prints (and writes to `analysis/`) coverage per planner, a status breakdown, total plans
and diversity, mean simulator-calls-per-behaviour, and the mean plans-per-budget curve.

## Resuming and iterating

`generate --skip-existing` drops the pairs that already have a result, so after a
partial sweep (or after adding a planner configuration) you regenerate and submit again
without redoing finished work.

## Smoke test

Without a cluster and without pddlgym, the harness itself is exercised by the
repository's own test suite (`tests/test_ltlbench.py`), which drives every stage over
the dependency-free toy environments. With pddlgym installed, a two-environment sweep
finishes in about a minute:

```bash
ltlbench generate --exp-dir exp-configurations/default --sandbox-dir /tmp/smoke \
    --pddlgym --envs PDDLEnvBaking-v0 PDDLEnvBlocks-v0
bash /tmp/smoke/run_local.sh 4
ltlbench analyze --sandbox-dir /tmp/smoke
```
