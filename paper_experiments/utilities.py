import os
import argparse

def create_parser():
    parser = argparse.ArgumentParser(description='Planning over simulators runner.')
    parser.add_argument('--env', type=str, help='planning task')
    parser.add_argument('--planner', type=str, help='planner to use')
    parser.add_argument('--index', type=int, help='problem index')
    parser.add_argument('--dump-dir', type=str, help='directory to dump the results')
    parser.add_argument('--k-plans', type=int, help='number of plans to generate', default=2)
    parser.add_argument('--use-goal-ordering', action='store_true', help='use goal ordering')
    parser.add_argument('--use-cost', action='store_true', help='use cost')
    return parser

def get_dump_file(args):
    use_goal = f'use_goal_y' if args.use_goal_ordering else 'use_goal_n'
    use_cost = f'use_cost_y' if args.use_cost else 'use_cost_n'
    return os.path.join(args.dump_dir, 'results', f"{args.env}_{args.planner}_{args.index}_{args.k_plans}_{use_goal}_{use_cost}.json")

def get_profile_file(args):
    use_goal = f'use_goal_y' if args.use_goal_ordering else 'use_goal_n'
    use_cost = f'use_cost_y' if args.use_cost else 'use_cost_n'
    return os.path.join(args.dump_dir, 'profiling', f"{args.env}_{args.planner}_{args.index}_{args.k_plans}_{use_goal}_{use_cost}.prof")

def get_error_file(args):
    use_goal = f'use_goal_y' if args.use_goal_ordering else 'use_goal_n'
    use_cost = f'use_cost_y' if args.use_cost else 'use_cost_n'
    return os.path.join(args.dump_dir, 'errors', f"{args.env}_{args.planner}_{args.index}_{args.k_plans}_{use_goal}_{use_cost}.txt")
