# ltlbench — benchmarking behaviour_planning_ltl

A benchmark harness for the diverse-planning library in this repository, modelled on
[ASPPlanners' `aspbench`](https://github.com/MFaisalZaki/ASPPlanners/tree/master/benchmarks):
the same six-stage flow, sandbox layout, status vocabulary and correctness rules,
adapted to planning over simulators — a run's payload is a *plan set*, so the metrics
are set-level (behaviour count, simulator calls per behaviour, plans per call budget)
rather than a single plan's length.

## Quickstart

```bash
./setup_benchmark.sh --yes            # venv + installs + default experiment + sandbox
# or by hand:
pip install -e ..                     # the library (ltlbench solve needs it)
pip install -e .                      # this harness (stdlib-only otherwise)
ltlbench init     --exp-dir exp-configurations/default
ltlbench generate --exp-dir exp-configurations/default --sandbox ../benchmark-run
../benchmark-run/run_local.sh 4       # or: sbatch via ../benchmark-run/slurm/submit_all.sh
ltlbench analyze  --sandbox ../benchmark-run --per-domain
ltlbench report   --sandbox ../benchmark-run
```

The default experiment runs the **builtin** track: five dependency-free simulators from
this repository's docs/tests, so the whole pipeline smoke-tests anywhere in seconds —
no pddlgym, no planiverse. It exists for exactly the reason aspbench keeps a fixture
smoke test: you validate the harness before you burn cluster time.

## Stages

| stage | what it does | needs the library? |
|---|---|---|
| `init` | writes `exp-details.json` + `planners/*.json` defaults | no |
| `tasks` | lists the task catalog the experiment selects | no |
| `generate` | writes the sandbox: `tasks.json`, one command per (planner, task), slurm job arrays, `run_local.sh` | no |
| `solve` | runs ONE pair under time/memory limits, writes one result JSON | **yes** |
| `analyze` | collects results into `analysis/results.csv`, `summary.txt`, `summary.json` | no |
| `report` | writes `report/results.txt`, booktabs `.tex` tables, `report.json` | no |

Only `solve` imports the planning stack (and per track, pddlgym/planiverse); every
other stage is stdlib. Generate a sweep on a laptop; only compute nodes need installs.

## Tracks

- **builtin** — `delivery`, `three-route`, `wide-delivery`, `revisit`, `fork-join`
  (see `ltlbench/builtin_envs.py`). Runs anywhere. `revisit` separates the novelty-rule
  configurations (the PDDLEnvGripper-v0 failure shape) and `fork-join` separates the
  closed-list configurations.
- **pddlgym** — the paper's PDDLGym domains (Baking, Blocks, Depot, Gripper,
  Easygripper, Travel, Meetpass). Needs `pip install '..[pddlgym]'` and planiverse's
  `PDDLGymEnv` wrapper (install planiverse with `--no-deps`, see the repository README).
- **planiverse** — puzznic, nasim, pandemic, mfgrl, urban_planning via
  `paper_experiments/run-benchmark.py`'s builders. Needs planiverse.

## The ablation experiment

`exp-configurations/ablation/` ships a ready-made five-way comparison in minimal
diffs — each pair isolates exactly one mechanism:

| tag | planner / search-config | isolates |
|---|---|---|
| `naive` | `fbi-ltl-naive`, `{}` | top-k baseline: no dimensions, nothing forbidden, same search as `iw-legacy` |
| `iw-legacy` | `fbi-ltl`, `{}` | the published planner: IW + trace-based behaviour forbidding |
| `iw-dfa` | `fbi-ltl`, `{"monitor": "progression"}` | behaviours compiled to DFAs, monitored incrementally |
| `bfws-plain` | `fbi-ltl`, `{"planner": "bfws", "heuristic": "none"}` | BFWS ordered by ⟨novelty, #g⟩ alone |
| `bfws-hb` | `fbi-ltl`, `{"planner": "bfws", "heuristic": "attract"}` | the behaviour heuristic h_B |

```bash
ltlbench generate --exp-dir exp-configurations/ablation --sandbox ../ablation-run
../ablation-run/run_local.sh 4
ltlbench analyze --sandbox ../ablation-run
```

How to read the results:

- **`naive` vs `iw-legacy`** run the same published search; only the dimensions differ
  (naive passes none, so nothing is ever forbidden), and naive is still *scored*
  against the full dimension set, exactly like the paper's `fbi-ltl-naive`. The
  **`behaviours`** column between the two is the value of behaviour forbidding itself.
  The `many-route` instance exists to keep this row informative at the benchmark's
  k=5 — five cost-2 routes share one behaviour, so top-k fills up on behaviourally
  identical plans (5 plans, 1 behaviour) while forbidding reaches the cost-3 behaviour;
  the smaller instances are exhausted by every planner at k=5 and tie.
- **`iw-legacy` vs `iw-dfa`** make *identical pruning decisions by construction* — the
  progression monitor reproduces `truth()`-on-prefix exactly — so solved, behaviours,
  plans and simulator calls must match row for row (a mismatch is a bug, not a
  finding). The isolated difference is monitoring cost: read **`mean-s`** /
  `solve_seconds` at equal simulator calls. Expect the DFA path to pay off on long
  prefixes and many forbidden behaviours (the real tracks with 30-minute budgets), and
  to be a wash or slightly behind on toy instances where compilation isn't amortised.
- **`bfws-plain` vs `bfws-hb`** differ only in the open-list tie-break, so
  **`calls/behaviour`** (guidance quality) is the impact column, with `behaviours` and
  `plans/1k-calls` guarding against the failure mode of trading plans for novelty.
- **`iw-*` vs `bfws-*`** additionally differ in completeness: the builtin `revisit`
  task is UNSOLVABLE for both IW rows and SOLVED for both BFWS rows by design.

A `tests/test_benchmark_harness.py` test pins the pairs as minimal diffs so the
ablation cannot drift. To ablate the other h_B variant, copy `bfws-hb.json` with
`"heuristic": "coverage"`; to ablate the §1 check reordering or the (state, q) closed
list, copy `iw-dfa.json` and add `"check_order": "behaviour_first"` or
`"closed_list": "state_q"`.

## Configuration

`exp-configurations/default/exp-details.json`:

```jsonc
{ "name": "default",
  "cfgs": { "timelimit": "00:30:00", "memorylimit": "8GB",          // "30m" / 1800 also fine
            "slurm-time-headroom": "00:05:00", "slurm-memory-headroom": "1GB",
            "slurm": { "cpus-per-task": 1, "partition": null, "account": null, "qos": null,
                       "max-parallel-jobs": 50, "max-array-size": 1000, "extra-directives": [] } },
  "tasks": { "tracks": ["builtin"], "max-instances-per-domain": 0,   // 0 = all
             "include-domains": [], "exclude-domains": [] } }
```

`planners/<name>.json` — one file per configuration; **every `.json` in the directory
is benchmarked** (delete the file to drop one):

```jsonc
{ "planner-tag": "fbi-ltl-bfws",          // unique; names the results dir + CSV column
  "planner": "fbi-ltl",                   // "fbi-ltl" | "fbi-ltl-naive" (top-k baseline)
  "k": 5,                                 // plans requested per task
  "search-config": { "planner": "bfws", "heuristic": "attract", "reachable_prune": true },
  "tracks": ["builtin", "pddlgym"],       // optional; omit = all tracks
  "comment": ["free-form, ignored"] }
```

`search-config` is passed verbatim to `SearchConfig.from_dict` — every flag documented
in `docs/06-search-configurations.md` is benchmarkable. `{}` is the published planner.

## Sandbox layout

```
sandbox/
├── tasks.json                        the attempted (planner, task) pairs — the denominator
├── cmds/<planner-tag>.txt            one command per line
├── cmds/generated_cmds.sh
├── slurm/ltlbench-<tag>[.N].sbatch   one job array per planner; index N runs line N of the cmd file
├── slurm/submit_all.sh, slurm/logs/
├── run_local.sh                      GNU parallel when present, else a hand-rolled throttle
├── results/<planner-tag>/<slug>.json (+ .running markers while a pair runs)
├── errors/<tag>__<slug>.log          tracebacks for ERROR rows
├── analysis/                         results.csv, summary.txt, summary.json
└── report/                           results.txt, coverage.tex, diversity-score.tex, report.json
```

## Statuses and correctness rules

`SOLVED` (returned ≥ 1 plan), `UNSOLVABLE` (search exhausted, 0 plans), `TIMEOUT`,
`MEMOUT`, `ERROR`, plus `KILLED` (stale `.running` marker, no result) and `MISSING`
(pair in `tasks.json` with neither) synthesized by the analyzer.

- Limits are enforced twice: in-process (`signal.alarm` + rlimits, and the remaining
  budget is handed to `planner.solver_timeout`) and by slurm with headroom on top, so
  runs report their own TIMEOUT/MEMOUT instead of vanishing.
- `solve` always exits 0 — a recorded TIMEOUT is a successful measurement.
- A run that times out with a partial plan set is still `SOLVED`; the metrics record
  what the budget bought, which is the quantity the diversity comparison needs.
- Coverage is computed over everything `tasks.json` says was attempted; `MISSING` is
  counted, never silently dropped.
- `analyze` and `report` share `load_rows`/`is_solved`, so they cannot disagree.

## Metrics

Per run: `behaviour-count` (the paper's `BehaviourDiversityCount`, always scored
against the full dimension set — the naive baseline too), `plans-found`, `k-satisfied`,
`plan-lengths`, `simulator-calls` (successor expansions + resets + replays),
`simulator-calls-per-behaviour`, `plans-per-1k-simulator-calls`, `nodes-generated`,
`searches`, `peak-memory-mb`.

The report's diversity score is the analogue of aspbench's IPC quality score: per task,
`behaviour_count / best_behaviour_count`, summed per track.

Not ported from aspbench: the matplotlib figure suite — the tables carry the numbers,
and `report.json` has everything a plotting script needs.

## Resuming a sweep

`generate --skip-existing` emits commands that skip pairs whose result JSON already
exists, so re-submitting after a partial run only computes what is missing.
