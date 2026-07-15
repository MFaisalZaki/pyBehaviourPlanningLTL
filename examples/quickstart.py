"""Generate a set of behaviourally diverse plans for a PDDLGym problem.

Run with:
    python examples/quickstart.py
"""

import warnings

warnings.filterwarnings("ignore")  # pddlgym imports the unmaintained `gym` package.

import pddlgym
from planiverse.simulator.wrappers.pddlgymenv import PDDLGymEnv

from behaviour_planning_ltl.bss.behaviour_diversity_count import BehaviourDiversityCount
from behaviour_planning_ltl.bss.features.cost_bound import CostBoundTreeSearch
from behaviour_planning_ltl.bss.features.goal_predicate_ordering import GoalPredicatesOrderingTreeSearch
from behaviour_planning_ltl.fbi.planner import ForbiddenBehaviorLTLPlanner

ENV_NAME = "PDDLEnvBaking-v0"
PROBLEM_INDEX = 0
K = 3


def build_env(env_name, problem_index):
    """Wrap a PDDLGym environment in the simulator interface the planner expects."""
    gym_env = pddlgym.make(env_name)
    gym_env.fix_problem_index(problem_index)
    gym_env.env.seed(0)
    gym_env.reset()
    return PDDLGymEnv(env_name, gym_env)


def main():
    env = build_env(ENV_NAME, PROBLEM_INDEX)

    # Each dimension turns a state/action trace into LTLf atoms. Together they
    # define what counts as a distinct "behaviour".
    dimensions = [
        GoalPredicatesOrderingTreeSearch({"env": env}),
        CostBoundTreeSearch({"env": env}),
    ]

    planner = ForbiddenBehaviorLTLPlanner(env, dimensions)
    plans = planner.plan(K)

    print(f"{ENV_NAME} (problem {PROBLEM_INDEX}), requested k={K}")
    print(f"returned {len(plans)} plans")

    for i, plan in enumerate(sorted(plans, key=lambda p: len(p.actions))):
        print(f"\n[plan {i}] {len(plan.actions)} actions")
        print("  " + " -> ".join(map(str, plan.actions)))
        print(f"  behaviour: {plan.behaviour}")

    # Recount behaviours over the returned plans; this is the metric the paper reports.
    counter = BehaviourDiversityCount(env, plans, dimensions)
    print(f"\nbehaviour diversity count: {counter.count()}")


if __name__ == "__main__":
    main()
