import os
import pddlgym
import time
import json
import cProfile
from copy import deepcopy

from behaviour_planning_simulators.tree_search.shortcuts import GoalPredicateOrderingTreeSearch
from behaviour_planning_simulators.tree_search.shortcuts import CostBoundTreeSearch
from behaviour_planning_simulators.tree_search.shortcuts import ResourcesTreeSearch
from behaviour_planning_simulators.tree_search.shortcuts import BehaviourSpaceTreeSearch
from behaviour_planning_simulators.tree_search.shortcuts import ForbidBehaviourIterativeTreeSearch
from behaviour_planning_simulators.tree_search.shortcuts import BehaviourCountTreeSearch
from behaviour_planning_simulators.tree_search.fbi.planner.utilities import IWiPlanner

from planiverse.simulator.simulator import Simulator
from planiverse.problems.retro_games.puzznic import PuzznicGame

from utilities import create_parser, read_planner_details, get_dump_file, get_profile_file, get_error_file
from other_dims import ScoreTreeSearch

def get_resources_env(envname, env):

    env_object_map = {
        "PDDLEnvGripper-v0": {
            "objects": [
                "right:default",
                "left:default"
            ]
        },
        "PDDLEnvEasygripper-v0": {
            "objects": [
                "left:gripper",
                "right:gripper"
            ]
        },
        "PDDLEnvDepot-v0": {
            "objects": [
                "truck1:truck",
                "truck0:truck"
            ]
        },
        "PDDLEnvBaking-v0": {
            "objects": [
                "oven-0:oven",
                "oven-1:oven"
            ]
        },
        "PDDLEnvTravel-v0": {
            "objects": [
                "car-3:car",
                "car-1:car",
                "plane-1:plane",
                "plane-6:plane",
                "plane-2:plane",
                "plane-3:plane",
                "plane-7:plane",
                "plane-0:plane",
                "plane-5:plane",
                "car-2:car",
                "plane-4:plane",
                "plane-8:plane"
            ]
        },
        "PDDLEnvMeetpass-v0": {
            "objects": [
                "train1:default",
                "train2:default"
            ]
        }
    }
    # return []
    if envname not in env_object_map: return []
    # reset the env and get the objects inside this env.
    init_state, _ = env.reset()
    return list(filter(lambda o: str(o) in env_object_map[envname]["objects"], init_state.objects))



def run(args, expdetails) -> dict:
    envname = args.env

    # This is how to use the pddlgym.
    env = pddlgym.make(envname)
    env.env.fix_problem_index(args.index)
    env.env.seed(0)
    initstate, _ = env.reset()

    # this is how puzznic is used.
    # env = PuzznicGame("""######\n#12c0#\n###00#\n#0000#\n#2001#\n##21##\n######""")
    env = PuzznicGame("""#######\n#  c ##\n#  1  #\n#  2  #\n# 13  #\n# 24  #\n#243 3#\n#######""")
    env = Simulator(env)

    planner, planner_details = read_planner_details(args, env)

    start_time = time.time()
    match planner_details['planner']:
        case 'iwk':
            dims = [eval(d[0])(eval(d[1], {'env': deepcopy(env), 'envname': envname, 'get_resources_env': get_resources_env})) for d in planner_details['dims']]
            planner = ForbidBehaviourIterativeTreeSearch(deepcopy(env), planner, BehaviourSpaceTreeSearch(deepcopy(env), dims))
            plans   = planner.plan(args.k_plans)
        case 'topk-iw':
            dims = []
            planner = IWiPlanner(deepcopy(env))
            plans = planner.plan(get_k_solutions=args.k_plans)
        case 'iw-pre-gen':
            dims = []
            planner = IWiPlanner(deepcopy(env))
            #contruct the tree.
            planner.plan(get_k_solutions=args.k_plans)
            plans = []
        case _:
            raise ValueError(f"Unknown planner tag: {planner_details['tag']}")
    end_time = time.time()
    
    
    # we need to read this from the planner.
    dims = dims if len(dims) > 0 else [eval(d[0])(eval(d[1], {'env': deepcopy(env), 'envname': envname, 'get_resources_env': get_resources_env})) for d in expdetails['behaviour-count-dim']]
    
    bspace_counter = BehaviourCountTreeSearch(deepcopy(env), dims, plans)

    # Now we need to create a results dictionary.
    results = {
        'plan': list(map(lambda e: (str(e[0]), e[1]), bspace_counter.planbehaviourmap)),
        'behaviour-count': bspace_counter.count(),
        'env': envname,
        'planner': planner_details['planner'],
        'tag': args.tag,
        'index': args.index,
        'time_taken': round(end_time - start_time, 2),
        'k-plans': args.k_plans,
        'dims' : expdetails['behaviour-count-dim'] if len(planner_details['dims']) == 0 else planner_details['dims'],
        'dims-domains': bspace_counter.get_dimensions_domains()
    }
    # Dump the results.
    with open(get_dump_file(args, expdetails), 'w') as f:
        json.dump(results, f, indent=4)

    return 0

if __name__ == "__main__":
    args = create_parser().parse_args()
    os.makedirs(args.dump_dir, exist_ok=True)
    os.makedirs(os.path.join(args.dump_dir, 'results'), exist_ok=True)
    os.makedirs(os.path.join(args.dump_dir, 'profiling'), exist_ok=True)
    os.makedirs(os.path.join(args.dump_dir, 'errors'), exist_ok=True)

    expdetails = None
    with open(args.exp_details, 'r') as f:
        expdetails = json.load(f)
    
    run(args, expdetails)