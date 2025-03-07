import os
import argparse

def create_parser():
    parser = argparse.ArgumentParser(description='Planning over simulators runner.')
    parser.add_argument('--env', type=str, help='planning task')
    parser.add_argument('--index', type=int, help='problem index')
    parser.add_argument('--dump-dir', type=str, help='directory to dump the results')
    parser.add_argument('--k-plans', type=int, help='number of plans to generate', default=2)
    parser.add_argument('--planner-details', type=str, help='planner exp')
    parser.add_argument('--exp-details', type=str, help='experiment details')
    parser.add_argument('--tag', type=str, help='tag for the planner')
    return parser

def get_dump_file(args, expdetails):
    return os.path.join(args.dump_dir, 'results', f"{args.tag}_{args.env}_{args.index}_{args.k_plans}_{'_'.join(map(lambda d:d[0], expdetails['behaviour-count-dim']))}.json")

def get_profile_file(args, expdetails):
    return os.path.join(args.dump_dir, 'profiling', f"{args.tag}_{args.env}_{args.index}_{args.k_plans}_{'_'.join(map(lambda d:d[0], expdetails['behaviour-count-dim']))}.prof")

def get_error_file(args, expdetails):
    return os.path.join(args.dump_dir, 'errors', f"{args.tag}_{args.env}_{args.index}_{args.k_plans}_{'_'.join(map(lambda d:d[0], expdetails['behaviour-count-dim']))}.txt")

def read_planner_details(args, env):
    from behaviour_planning_simulators.tree_search.fbi.planner.utilities import IWiPlanner
    plannermap = {
        "iwk": IWiPlanner,
        "topk-iw": IWiPlanner
    }
    import json
    with open(args.planner_details, 'r') as f:
        details = json.load(f)
        assert details['planner'] in plannermap, "Unkown planner select"
        return plannermap[details['planner']](env), details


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

