import os
import argparse
import cProfile
import pddlgym
import time
import json

from behaviour_planning_simulators.tree_search.shortcuts import GoalPredicateOrderingTreeSearch
from behaviour_planning_simulators.tree_search.shortcuts import CostBoundTreeSearch
from behaviour_planning_simulators.tree_search.shortcuts import BehaviourSpaceTreeSearch
from behaviour_planning_simulators.tree_search.shortcuts import ForbidBehaviourIterativeTreeSearch

from utilities import create_parser, get_dump_file, get_profile_file, get_error_file

def run(args) -> dict:
    envname = args.env
    index = args.index

    env = pddlgym.make(envname)
    env.env.fix_problem_index(index)

    dims   = []
    if args.use_goal_ordering: dims  += [GoalPredicateOrderingTreeSearch(env)]
    if args.use_cost: dims  += [CostBoundTreeSearch(50)]
    
    bspace = BehaviourSpaceTreeSearch(env, dims)
    pass
    # env, planner, bspace
    planner = ForbidBehaviourIterativeTreeSearch(env, args.planner, bspace)
    plans   = planner.plan(args.k_plans)
    pass
    
    # match planner:
    #     case "astar":
    #         planner = TreeSearchPlanner(env, bspace, GoalCountHeuristic(env), True)
    #     case "greedy":
    #         planner = TreeSearchPlanner(env, bspace, GoalCountHeuristic(env), False)
    #     case "mcrw":
    #         planner = MCRW(env, GoalCountHeuristic(env), bspace, StepType.STATE)
    #     case "iwk":
    #         planner = IWKPlanner(env, bspace)
    #     case _:
    #         raise ValueError(f"Unknown planner: {planner}")
    
    # start_time = time.time()
    # plans = fbi(planner, args.k_plans)
    # end_time = time.time()
    # if len(plans) == 0: return

    # # Now we need to create a results dictionary.
    # results = {
    #     'plan': list(map(lambda p: [str(p[0]), p[1]], plans)),
    #     'env': envname,
    #     'planner': args.planner,
    #     'index': index,
    #     'time_taken': round(end_time - start_time, 2),
    #     'k-plans': args.k_plans,
    #     'dims' : {
    #         'goal_ordering': args.use_goal_ordering,
    #         'cost': args.use_cost
    #     }
    # }

if __name__ == "__main__":
    args = create_parser().parse_args()
    os.makedirs(args.dump_dir, exist_ok=True)
    os.makedirs(os.path.join(args.dump_dir, 'results'), exist_ok=True)
    os.makedirs(os.path.join(args.dump_dir, 'profiling'), exist_ok=True)
    os.makedirs(os.path.join(args.dump_dir, 'errors'), exist_ok=True)
    run(args)
    # try:
    #     cProfile.runctx('run(args)', {'args':args, 'run': run}, {}, filename=get_profile_file(args))
    # except Exception as e:
    #     with open(get_error_file(args), 'w') as f:
    #         f.write(str(e))
    pass