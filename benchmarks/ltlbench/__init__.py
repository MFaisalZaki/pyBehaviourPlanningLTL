"""ltlbench — benchmark harness for behaviour_planning_ltl, modelled on ASPPlanners'
aspbench.

Design invariants carried over from aspbench:

- Only ``solve`` (runner.py) imports the planning stack. Everything else is stdlib, so
  a sweep can be generated on a laptop and only compute nodes need the library.
- ``Sandbox`` (generator.py) is the single source of truth for on-disk paths; the
  generator, analyzer and report all go through it.
- ``analyzer.load_rows`` and ``analyzer.is_solved`` are shared by analyze and report so
  the two can never disagree on the denominator.
- ``tasks.json`` records every (planner, task, k) run the sweep attempted; runs with no
  result become MISSING and stale ``.running`` markers become KILLED, so coverage is
  never computed over a quietly smaller denominator.
- The status vocabulary is harness-owned and decoupled from the library's exceptions;
  ``solve`` always exits 0 — a recorded TIMEOUT is a successful measurement.

What changes for diverse planning over simulators: a run's payload is a *plan set*, so
the per-run metrics are set-level — behaviour count (the paper's
BehaviourDiversityCount), plans found, simulator calls, simulator calls per behaviour,
and plans per 1k simulator calls — and "solved" means the run returned at least one
plan. And the number of plans requested, k, is a *sweep axis* rather than a constant:
every (planner, task) is run once per k in the experiment's ``k-values`` (5, 10, 100,
1000 by default), k is part of every on-disk path, and the analysis never averages over
it — a behaviour count is only comparable against another at the same k.
"""

__version__ = "0.1.0"
