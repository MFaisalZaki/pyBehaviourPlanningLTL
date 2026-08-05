"""ltlbench — benchmark harness for pyBehaviourPlanningLTL.

The FBI_LTL counterpart of ASPPlanners' `aspbench`: the same experiment
layout (exp-details.json + planners/*.json), the same four stages
(init/discover/generate → solve → analyze), one slurm job per
(planner-configuration, task) pair, and a results tree that aggregates into
coverage and behaviour-diversity tables.

Everything except `solve` is stdlib-only, so a sweep can be generated on a
laptop and only the compute nodes need behaviour_planning_ltl (and pddlgym /
planiverse for the non-toy suites).
"""

__version__ = '0.1.0'
