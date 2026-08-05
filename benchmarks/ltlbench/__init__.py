"""ltlbench — benchmark harness for pyBehaviourPlanningLTL.

The same shape as ASPPlanners' aspbench: an experiment directory holds limits
and planner configurations, ``generate`` writes one run command per
(planner, task) pair plus slurm job arrays, ``solve`` runs a single pair under
its own limits and dumps a JSON result, and ``analyze`` turns the results into
a coverage-and-diversity table. Everything except ``solve`` is stdlib-only.
"""

__version__ = "0.1.0"
