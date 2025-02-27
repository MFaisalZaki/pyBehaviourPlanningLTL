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
    from behaviour_planning_simulators.tree_search.fbi.planner.utilities import IWKPlanner, AStarPlanner, GreedyPlanner
    plannermap = {
        "astar": AStarPlanner,
        "greedy": GreedyPlanner,
        "iwk": IWKPlanner,
        "topk-iw": IWKPlanner
    }
    import json
    with open(args.planner_details, 'r') as f:
        details = json.load(f)
        assert details['planner'] in plannermap, "Unkown planner select"
        return plannermap[details['planner']](env), details