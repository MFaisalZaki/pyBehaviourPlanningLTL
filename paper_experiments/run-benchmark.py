import argparse
import os
import json
import time
import traceback
import cProfile
from behaviour_planning_ltl.bss.behaviour_diversity_count import BehaviourDiversityCount

def create_parser():
    parser = argparse.ArgumentParser(description='Planning over simulators runner.')
    parser.add_argument('--taskfile', type=str, help='task file in json format')
    return parser

def construct_results_file(taskdetails, env, plans, planner_metrics=None):
    resultsfile = {
        'plans': list(map(lambda p: '->'.join(map(str, p.actions)) + f'\n;behaviour: {p.behaviour}', plans)),
        'diversity-scores': {
            'behaviour-count': len(set(p.behaviour for p in plans))
        },
        'info' : {
            'domain' : taskdetails['envname'],
            'problem': taskdetails['index'],
            'planner': taskdetails['planner'],
            'tag' : taskdetails['planner'],
            'planning-type': 'simulation',
            'k': taskdetails['k'],
            'q': 1.0
        },
    }
    if planner_metrics is not None:
        # Search effort alongside the diversity count: what each behaviour cost in
        # simulator work, and what a call budget bought in plans.
        resultsfile['search-effort'] = {
            'simulator-calls': planner_metrics.get('simulator_calls'),
            'simulator-calls-per-behaviour': planner_metrics.get('simulator_calls_per_behaviour'),
            'plans-per-1k-simulator-calls': planner_metrics.get('plans_per_1k_simulator_calls'),
            'searches': planner_metrics.get('searches'),
            'wall-time-seconds': planner_metrics.get('wall_time_seconds'),
        }
    return resultsfile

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
    from planiverse.simulator.simulator import Simulator
    env = None
    domain_dims = []
    if envname in ['puzznic']:
        from planiverse.problems.retro_games.puzznic import PuzznicGame
        from env_dependent_dims import ScoreTreeSearch, MatchedBoxesTreeSearch
        _env = PuzznicGame()
        _env.fix_index(index)
        _, _ = _env.reset()
        domain_dims += [[ScoreTreeSearch, "{'env':env}"], [MatchedBoxesTreeSearch, "{'env':env}"]]
        env = Simulator(_env)
    elif envname in ['nasim']:
        from planiverse.problems.real_world_problems.cyber_security_network_attack.network_attack import EnvNASim
        from env_dependent_dims import CompromisedHostsTreeSearch
        _env = EnvNASim()
        _env.fix_index(index)
        _, _ = _env.reset()
        domain_dims += [[CompromisedHostsTreeSearch, "{'env':env}"]]
        env = Simulator(_env)
    elif envname in ['pandemic']:
        from planiverse.problems.real_world_problems.epidemic_control.environment import EpiEnv
        from env_dependent_dims import InterventionsDeployedTreeSearch, InfectionUtilityTreeSearch
        # TODO: Convert this cofiguration into a problem instance and use the set_index to select the problem instance.
        _env = EpiEnv(10, 40) # for development now.
        _env.fix_index(index)
        _, _ = _env.reset() # fix the horizon and the vaccine delay time.
        env = Simulator(_env)
        domain_dims += [[InterventionsDeployedTreeSearch, "{'env':env}"], [InfectionUtilityTreeSearch, "{'env':env}"]]
    elif envname in ['mfgrl']:
        from planiverse.problems.real_world_problems.manufacturing_environment.mfenv import MfgEnv
        from env_dependent_dims import ManufacturingResourcesTreeSearch, ManufacturingCostTreeSearch, ManufacturingUtilityTreeSearch
        _env = MfgEnv()
        _env.fix_index(index)
        _, _ = _env.reset()
        domain_dims += [[ManufacturingCostTreeSearch, "{'env':env}"], [ManufacturingUtilityTreeSearch, "{'env':env}"], [ManufacturingResourcesTreeSearch, "{'env':env}"]]
        env = Simulator(_env)
    elif envname in ['urban_planning']:
        from planiverse.problems.real_world_problems.urban_planning.environment import UrbanPlanningEnv
        from env_dependent_dims import SustainabilityTreeSearch, DiversityTreeSearch
        _env = UrbanPlanningEnv(horizon=7)  # Example horizon, adjust as needed
        _env.fix_index(index)
        _, _ = _env.reset()
        domain_dims += [[SustainabilityTreeSearch, "{'env':env}"], [DiversityTreeSearch, "{'env':env}"]]
        env = Simulator(_env)
    else:
        import pddlgym
        from pddlgym.structs import Literal, LiteralConjunction
        from pddlgym.prolog_interface import PrologInterface
        from pddlgym.core import get_successor_states

        from planiverse.simulator.wrappers.pddlgymenv import PDDLGymEnv
        from behaviour_planning_ltl.bss.features.cost_bound import CostBoundTreeSearch
        from behaviour_planning_ltl.bss.features.goal_predicate_ordering import GoalPredicatesOrderingTreeSearch
        from behaviour_planning_ltl.bss.features.resources import ResourcesTreeSearch
        # This is how to use the pddlgym.
        _env = pddlgym.make(envname)
        _env.fix_problem_index(index)
        _env.env.seed(0)
        _env.reset()
        env = PDDLGymEnv(envname, _env)
        domain_dims = [[GoalPredicatesOrderingTreeSearch, "{'env':env}"], [CostBoundTreeSearch, "{'env':env}"]]

    
    assert env is not None, f"Environment {envname} could not be created."
    return env, [d[0](eval(d[1], {'env': env, 'envname': envname, 'get_resources_env': get_resources_env})) for d in domain_dims]

def run_fbi_ltl(taskdetails):
    from behaviour_planning_ltl.fbi.planner import ForbiddenBehaviorLTLPlanner
    from behaviour_planning_ltl.bss.search_config import SearchConfig
    env, dims = get_env_and_dims(taskdetails['envname'], taskdetails['index'])
    # Optional per-task search configuration; absent means the published defaults.
    config = SearchConfig(**taskdetails.get('search-config', {}))
    planner = ForbiddenBehaviorLTLPlanner(env, [] if 'naive' in taskdetails['planner'] else dims,
                                          config=config)
    plans   = planner.plan(taskdetails['k'])
    bspace  = BehaviourDiversityCount(env, plans, dims)
    bspace.count()
    return construct_results_file(taskdetails, env, bspace.planslist, planner.metrics())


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


if __name__ == "__main__":
    args = create_parser().parse_args()

    profiling_dir = os.path.join(os.path.dirname(args.taskfile), '..', 'profiling')
    errors_dir    = os.path.join(os.path.dirname(args.taskfile), '..', 'errors')
    os.makedirs(profiling_dir, exist_ok=True)
    os.makedirs(errors_dir, exist_ok=True)

    try:
        cProfile.runctx('solve(args)', {'args':args, 'solve': solve}, {}, filename=os.path.join(profiling_dir, os.path.basename(args.taskfile) + '.prof'))
    except Exception as e:
        with open(os.path.join(errors_dir, os.path.basename(args.taskfile)), 'w') as f:
            f.write(traceback.format_exc())