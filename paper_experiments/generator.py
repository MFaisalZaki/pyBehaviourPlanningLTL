import argparse
import os
import pddlgym
import json
from collections import defaultdict
import re

def create_parser():
    parser = argparse.ArgumentParser(description='Planning over simulators runner.')
    parser.add_argument('--exp-dir', type=str, help='directory to dump the results')
    parser.add_argument('--sandbox-dir', type=str, help='directory to dump the slurm logs')
    parser.add_argument('--venv-dir', type=str, help='virtual env directory')
    return parser

def get_envs():
    return list(['puzznic', 'nasim', 'pandemic']) + list(filter(lambda e: 'PDDL' in e and not 'Test' in e, pddlgym.gym.envs.registry.keys())) # fixing the envs for now 

def get_problems_count(envname):
    if envname in ['puzznic'] : return (envname, 50)
    if envname in ['nasim'] : return (envname, 18)
    if envname in ['pandemic']: return (envname, 7)
    # assert False, f"Unknown environment {envname}"
    return (envname, len(pddlgym.make(envname).env.problems))

def get_planners(dir):
    ret_planners = []
    for plannerfile in os.listdir(os.path.join(dir, 'planners')):
        file = os.path.join(dir, 'planners', plannerfile)
        if not os.path.isfile(file): continue
        if not file.endswith('.json'): continue
        with open(file, 'r') as f:
            plannerdata = json.load(f)
            ret_planners.append((plannerdata['tag'], plannerdata, file))
    return ret_planners

def get_slurm_command(cmd, taskname, timelimt, memorylimit, slurmdumpdir):
    return f"""#!/bin/bash
#SBATCH --job-name={taskname}
#SBATCH -e {slurmdumpdir}/{taskname}.error
#SBATCH -o {slurmdumpdir}/{taskname}.output
#SBATCH --cpus-per-task=1
#SBATCH --mem={memorylimit}
#SBATCH --time={timelimt}

{cmd}
"""

if __name__ == "__main__":
    args = create_parser().parse_args()

    assert os.path.exists(args.venv_dir), f"Virtual env directory {args.venv_dir} does not exist"
    
    expdetails = None
    with open (os.path.join(args.exp_dir, 'exp-details.json'), 'r') as f:
        expdetails = json.load(f)
    
    args.sandbox_dir = f"{args.sandbox_dir}-{expdetails['name']}"
    
    
    cmds_dir = os.path.join(args.sandbox_dir, 'cmds')
    slurmdumpdir = os.path.join(args.sandbox_dir, 'slurm')
    os.makedirs(args.sandbox_dir, exist_ok=True)
    os.makedirs(os.path.join(args.sandbox_dir, 'results'), exist_ok=True)
    os.makedirs(os.path.join(args.sandbox_dir, 'profiling'), exist_ok=True)
    os.makedirs(os.path.join(args.sandbox_dir, 'errors'), exist_ok=True)
    os.makedirs(os.path.join(args.sandbox_dir, 'runs'), exist_ok=True)
    os.makedirs(cmds_dir, exist_ok=True)
    os.makedirs(slurmdumpdir, exist_ok=True)

    runner_file = os.path.join(os.path.dirname(__file__), 'run.py')

    # 
    count_domain_map = defaultdict(list)
    for domain, count in map(lambda e: get_problems_count(e), get_envs()):
        if not 'PDDL' in domain: continue
        if count == 0: continue
        # domain = domain.replace('1', '').replace('2', '').replace('3', '').replace('4', '').replace('5', '').replace('6', '').replace('7', '').replace('8', '').replace('9', '').replace('0', '')
        # count_domain_map[domain.split('-')[0]].append(count)
        count_domain_map[domain].append(count)
    {k: sum(v) for k, v in count_domain_map.items()}

    created_files = []
    for envname, count in list(map(lambda e: get_problems_count(e), get_envs())):
        for i in range(count):
            for plannertag, plannerdetails, plannerfile in get_planners(args.exp_dir):
                for k in expdetails['k']:
                    if k in [1] and 'diverse' in plannertag: 
                        continue
                    tmpdir_name = os.path.join(args.sandbox_dir, 'runs', f"{plannertag}_{envname}_{i}_{k}") 
                    os.makedirs(tmpdir_name, exist_ok=True)
                    cmd = 'source ' + os.path.join(args.venv_dir, 'bin', 'activate') + ' && '
                    cmd += f'mkdir -p {tmpdir_name} && cd {tmpdir_name} && '
                    cmd += f"python {runner_file} --env {envname} --index {i} --planner-details {plannerfile} --tag {plannertag} --k-plans {k} --dump-dir {args.sandbox_dir} --exp-details {os.path.join(args.exp_dir, 'exp-details.json')}"
                    cmd += f" && deactivate"
                    cmdfile = os.path.join(cmds_dir, f"{envname}_{plannertag}_{i}_{k}.sh")
                    with open(cmdfile, 'w') as f:
                        timelimit = expdetails['timelimit']
                        memorylimit = expdetails['memorylimit']
                        if envname in ['pandemic']:
                            timelimit = '00:90:00'
                            memorylimit = '32G'

                        f.write(get_slurm_command(cmd, f"{envname}_{plannertag}_{i}_{k}", timelimit, memorylimit, slurmdumpdir))
                    created_files.append(cmdfile)
    pass