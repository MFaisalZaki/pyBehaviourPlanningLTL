# import os
# 
# import time
# import json
# import cProfile
# from copy import deepcopy

# from behaviour_planning_ltl.tree_search.shortcuts import GoalPredicateOrderingTreeSearch
# from behaviour_planning_ltl.tree_search.shortcuts import CostBoundTreeSearch
# from behaviour_planning_ltl.tree_search.shortcuts import ResourcesTreeSearch
# from behaviour_planning_ltl.tree_search.shortcuts import BehaviourSpaceTreeSearch
# from behaviour_planning_ltl.tree_search.shortcuts import ForbidBehaviourIterativeTreeSearch
# from behaviour_planning_ltl.tree_search.shortcuts import BehaviourCountTreeSearch
# from behaviour_planning_ltl.tree_search.fbi.planner.utilities import IWiPlanner, MonteCarlo

# from utilities import create_parser, read_planner_details, get_dump_file, get_profile_file, get_error_file, get_resources_env
# from other_dims import ManufacturingResourcesTreeSearch, ManufacturingCostTreeSearch, ManufacturingUtilityTreeSearch, ScoreTreeSearch, MatchedBoxesTreeSearch, CompromisedHostsTreeSearch, InterventionsDeployedTreeSearch, InfectionUtilityTreeSearch
# from other_dims import SustainabilityTreeSearch, DiversityTreeSearch

# def run(args, expdetails) -> dict:
#     envname = args.env

#     domain_dims = []

#     if envname in ['puzznic']:
#         env = PuzznicGame()
#         env.fix_index(args.index)
#         _, _ = env.reset()
#         domain_dims += [["ScoreTreeSearch", "{'env':env}"], ["MatchedBoxesTreeSearch", "{'env':env}"]]
#     elif envname in ['nasim']:
#         env = EnvNASim()
#         env.fix_index(args.index)
#         _, _ = env.reset()
#         domain_dims += [["CompromisedHostsTreeSearch", "{'env':env}"]]
#     elif envname in ['pandemic']:
#         # TODO: Convert this cofiguration into a problem instance and use the set_index to select the problem instance.
#         env = EpiEnv(10, 40) # for development now.
#         env.fix_index(args.index)
#         _, _ = env.reset() # fix the horizon and the vaccine delay time.
#         domain_dims += [["InterventionsDeployedTreeSearch", "{'env':env}"], ["InfectionUtilityTreeSearch", "{'env':env}"]]
#     elif envname in ['mfgrl']:
#         env = MfgEnv()
#         env.fix_index(args.index)
#         _, _ = env.reset()
#         domain_dims += [["ManufacturingCostTreeSearch", "{'env':env}"], ["ManufacturingUtilityTreeSearch", "{'env':env}"], ["ManufacturingResourcesTreeSearch", "{'env':env}"]]
#     elif envname in ['urban_planning']:
#         env = UrbanPlanningEnv(horizon=7)  # Example horizon, adjust as needed
#         env.fix_index(args.index)
#         _, _ = env.reset()
#         domain_dims += [["SustainabilityTreeSearch", "{'env':env}"], ["DiversityTreeSearch", "{'env':env}"]]
#         # domain_dims += [["DiversityTreeSearch", "{'env':env}"]]
#         # domain_dims += [["SustainabilityTreeSearch", "{'env':env}"]]
#     else:
#         # This is how to use the pddlgym.
#         env = pddlgym.make(envname)
#         env.env.fix_problem_index(args.index)
#         env.env.seed(0)
#         initstate, _ = env.reset()
#         domain_dims = [["GoalPredicateOrderingTreeSearch", "{'env':env}"], ["CostBoundTreeSearch", "{'env':env}"]]

#     env = Simulator(env)

#     planner, planner_details = read_planner_details(args, env)

#     start_time = time.time()
#     match planner_details['planner']:
#     # let's try the mcts.
#     # match 'mcts-pre-gen':
#         case 'iwk':
#             # Do we need the deepcopy here?
#             dims = [eval(d[0])(eval(d[1], {'env': env, 'envname': envname, 'get_resources_env': get_resources_env})) for d in domain_dims]
#             planner = ForbidBehaviourIterativeTreeSearch(env, planner, BehaviourSpaceTreeSearch(env, dims))
#             plans   = planner.plan(args.k_plans)
#         case 'topk-iw':
#             dims = []
#             planner = IWiPlanner(env)
#             plans = planner.plan(get_k_solutions=args.k_plans)
#         case 'mcts-pre-gen':
#             dims = []
#             planner = MonteCarlo(env)
#             planner.simulate(1000)
#             planner.extract_plans(diversity=0.3, k=100)
#             plans = []
#         case _:
#             raise ValueError(f"Unknown planner tag: {planner_details['tag']}")
#     end_time = time.time()
    
    
#     # we need to read this from the planner.
#     dims = [eval(d[0])(eval(d[1], {'env': env, 'envname': envname, 'get_resources_env': get_resources_env})) for d in domain_dims]
    
#     bspace_counter = BehaviourCountTreeSearch(env, dims, plans)

#     # Now we need to create a results dictionary.
#     results = {
#         'plan': list(map(lambda e: (' | '.join([str(a) for a in e[0]]), e[1]), bspace_counter.planbehaviourmap)),
#         'behaviour-count': bspace_counter.count(),
#         'env': envname,
#         'planner': planner_details['planner'],
#         'tag': args.tag,
#         'index': args.index,
#         'time_taken': round(end_time - start_time, 2),
#         'k-plans': args.k_plans,
#         'dims' : [d.__class__.__name__ for d in dims],
#         'dims-domains': bspace_counter.get_dimensions_domains()
#     }
#     # Dump the results.
#     with open(get_dump_file(args, expdetails), 'w') as f:
#         json.dump(results, f, indent=4)

#     return 0

import argparse
import os
import json
import time

def create_parser():
    parser = argparse.ArgumentParser(description='Planning over simulators runner.')
    parser.add_argument('--taskfile', type=str, help='task file in json format')
    return parser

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

def get_env_and_dims(envname, index):
    env = None
    domain_dims = []
    if envname in ['puzznic']:
        from planiverse.problems.retro_games.puzznic import PuzznicGame
        from env_dependent_dims import ScoreTreeSearch, MatchedBoxesTreeSearch
        env = PuzznicGame()
        env.fix_index(index)
        _, _ = env.reset()
        domain_dims += [[ScoreTreeSearch, "{'env':env}"], [MatchedBoxesTreeSearch, "{'env':env}"]]
    elif envname in ['nasim']:
        from planiverse.problems.real_world_problems.cyber_security_network_attack.network_attack import EnvNASim
        from env_dependent_dims import CompromisedHostsTreeSearch
        env = EnvNASim()
        env.fix_index(index)
        _, _ = env.reset()
        domain_dims += [[CompromisedHostsTreeSearch, "{'env':env}"]]
    elif envname in ['pandemic']:
        from planiverse.problems.real_world_problems.epidemic_control.environment import EpiEnv
        from env_dependent_dims import InterventionsDeployedTreeSearch, InfectionUtilityTreeSearch
        # TODO: Convert this cofiguration into a problem instance and use the set_index to select the problem instance.
        env = EpiEnv(10, 40) # for development now.
        env.fix_index(index)
        _, _ = env.reset() # fix the horizon and the vaccine delay time.
        domain_dims += [[InterventionsDeployedTreeSearch, "{'env':env}"], [InfectionUtilityTreeSearch, "{'env':env}"]]
    elif envname in ['mfgrl']:
        from planiverse.problems.real_world_problems.manufacturing_environment.mfenv import MfgEnv
        from env_dependent_dims import ManufacturingResourcesTreeSearch, ManufacturingCostTreeSearch, ManufacturingUtilityTreeSearch
        env = MfgEnv()
        env.fix_index(index)
        _, _ = env.reset()
        domain_dims += [[ManufacturingCostTreeSearch, "{'env':env}"], [ManufacturingUtilityTreeSearch, "{'env':env}"], [ManufacturingResourcesTreeSearch, "{'env':env}"]]
    elif envname in ['urban_planning']:
        from planiverse.problems.real_world_problems.urban_planning.environment import UrbanPlanningEnv
        from env_dependent_dims import SustainabilityTreeSearch, DiversityTreeSearch
        env = UrbanPlanningEnv(horizon=7)  # Example horizon, adjust as needed
        env.fix_index(index)
        _, _ = env.reset()
        domain_dims += [[SustainabilityTreeSearch, "{'env':env}"], [DiversityTreeSearch, "{'env':env}"]]
    else:
        import pddlgym
        from behaviour_planning_ltl.bss.features.cost_bound import CostBoundTreeSearch
        from behaviour_planning_ltl.bss.features.goal_predicate_ordering import GoalPredicatesOrderingTreeSearch
        from behaviour_planning_ltl.bss.features.resources import ResourcesTreeSearch
        # This is how to use the pddlgym.
        env = pddlgym.make(envname)
        env.env.fix_problem_index(index)
        env.env.seed(0)
        _, _ = env.reset()
        domain_dims = [[GoalPredicatesOrderingTreeSearch, "{'env':env}"], [CostBoundTreeSearch, "{'env':env}"]]

    from planiverse.simulator.simulator import Simulator
    assert env is not None, f"Environment {envname} could not be created."
    return Simulator(env), [d[0](eval(d[1], {'env': env, 'envname': envname, 'get_resources_env': get_resources_env})) for d in domain_dims]




def run_fbi_ltl(taskdetails):
    from behaviour_planning_ltl.fbi.planner import ForbiddenBehaviorLTLPlanner
    env, dims = get_env_and_dims(taskdetails['envname'], taskdetails['index'])
    planner = ForbiddenBehaviorLTLPlanner(env, [] if 'naive' in taskdetails['planner'] else dims)
    plans   = planner.plan(taskdetails['k'])
    pass


def solve(args):
    taskdetails = None
    with open(args.taskfile, 'r') as f:
        taskdetails = json.load(f)
    
    os.makedirs(taskdetails['errordir'], exist_ok=True)

    ret_details = {}
    start_time = time.time()
    match taskdetails['planner']:
        case 'fbi-ltl' | 'fbi-ltl-naive':
            ret_details = run_fbi_ltl(taskdetails)
        case _:
            assert False, f"Unknown planning type {taskdetails['planning-type']}"
    end_time = time.time()
    ret_details['total-time-seconds'] = end_time - start_time

    outputpath = os.path.join(taskdetails['outputdir'], f'{taskdetails["taskname"]}-results.json')
    os.makedirs(taskdetails['outputdir'], exist_ok=True)
    if len(ret_details) == 0: return
    with open(outputpath, 'w') as f:
        json.dump(ret_details, f, indent=4)

    pass


if __name__ == "__main__":
    args = create_parser().parse_args()
    # for debugging
    solve(args)
    
    
    # # run(args, expdetails)
    # try:
    #     cProfile.runctx('run(args, expdetails)', {'args':args, 'run': run, 'expdetails': expdetails}, {}, filename=get_profile_file(args, expdetails))
    # except Exception as e:
    #     with open(get_error_file(args, expdetails), 'w') as f:
    #         f.write(str(e))
    pass