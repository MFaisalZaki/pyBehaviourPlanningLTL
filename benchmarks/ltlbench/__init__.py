"""ltlbench — benchmark harness for pyBehaviourPlanningLTL.

The same shape as ASPPlanners' aspbench: an experiment directory (limits + planner
configurations), a discover/generate/solve/analyze pipeline, one slurm job per
(planner, task) pair, JSON results, and a coverage-and-diversity report. Everything
except `solve` (and `discover`, whose tasks live inside the installed pddlgym package
rather than in a cloned repository) is stdlib-only.
"""

__version__ = '0.1.0'
