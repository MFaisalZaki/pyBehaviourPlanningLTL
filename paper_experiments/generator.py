import argparse
import os
import pddlgym

def create_parser():
    parser = argparse.ArgumentParser(description='Planning over simulators runner.')
    parser.add_argument('--dump-dir', type=str, help='directory to dump the results')
    parser.add_argument('--cmds-dir', type=str, help='directory to dump the commands')
    parser.add_argument('--timelimit', type=str, help='time limit for each task')
    parser.add_argument('--memorylimit', type=str, help='memory limit for each task')
    parser.add_argument('--slurmdumpdir', type=str, help='directory to dump the slurm logs')
    parser.add_argument('--parition', type=str, help='slurm partition', default='sturm-part')
    parser.add_argument('--venv-dir', type=str, help='virtual env directory')
    return parser

def get_envs():
    return ["PDDLEnvDepot-v0", 
            "PDDLEnvSokoban-v0", 
            "PDDLEnvBlocks-v0", 
            "PDDLEnvDoors-v0", 
            "PDDLEnvFerry-v0", 
            "PDDLEnvElevator-v0", 
            "PDDLEnvMinecraft-v0",
            "PDDLEnvRovers-v0",
            "PDDLEnvLogistics98-v0",
            "PDDLEnvZenotravel-v0",
            "PDDLEnvSatellite-v0"
            ]

def get_problems_count(envname):
    return (envname, len(pddlgym.make(envname).env.problems))

def get_planners():
    return ["astar", "greedy", "iwk"]

def get_k_range():
    return [2, 5, 10, 100, 1000]

def get_dims_domains():
    return ["--use-goal-ordering", "--use-cost", "--use-goal-ordering --use-cost"]

def get_slurm_command(cmd, timelimt, memorylimit, slurmdumpdir, parition):
    return f"""#!/bin/bash
#SBATCH --job-name=task-%x-%j
#SBATCH --partition={parition}
#SBATCH -e {slurmdumpdir}/task-%x-%j.error
#SBATCH -o {slurmdumpdir}/task-%x-%j.output
#SBATCH --cpus-per-task=1
#SBATCH --mem={memorylimit}
#SBATCH --time={timelimt}

{cmd}
"""

if __name__ == "__main__":
    args = create_parser().parse_args()

    assert os.path.exists(args.venv_dir), f"Virtual env directory {args.venv_dir} does not exist"

    os.makedirs(args.dump_dir, exist_ok=True)
    os.makedirs(os.path.join(args.dump_dir, 'results'), exist_ok=True)
    os.makedirs(os.path.join(args.dump_dir, 'profiling'), exist_ok=True)
    os.makedirs(os.path.join(args.dump_dir, 'errors'), exist_ok=True)
    os.makedirs(os.path.join(args.dump_dir, 'runs'), exist_ok=True)
    os.makedirs(args.cmds_dir, exist_ok=True)
    os.makedirs(args.slurmdumpdir, exist_ok=True)

    runner_file = os.path.join(args.dump_dir, '..', 'runner.py')

    created_files = []
    for envname, count in list(map(lambda e: get_problems_count(e), get_envs())):
        for i in range(count):
            for planner in get_planners():
                for k in get_k_range():
                    for dims in get_dims_domains():
                        tmpdir_name = os.path.join(args.dump_dir, 'runs', f"{envname}_{planner}_{i}_{k}_{dims.replace('-','_').replace(' ', '_')}") 
                        cmd = 'source ' + os.path.join(args.venv_dir, 'bin', 'activate') + ' && '
                        cmd += f'mkdir -p {tmpdir_name} && cd {tmpdir_name} && '
                        cmd += f"python {runner_file} {dims} --env {envname} --planner {planner} --index {i} --k-plans {k} --dump-dir {args.dump_dir}"
                        cmd += f" && deactivate"
                        cmdfile = os.path.join(args.cmds_dir, f"{envname}_{planner}_{i}_{k}_{dims.replace('-','_').replace(' ', '_')}.sh")
                        with open(cmdfile, 'w') as f:
                            f.write(get_slurm_command(cmd, args.timelimit, args.memorylimit, args.slurmdumpdir, args.parition))
                        created_files.append(cmdfile)