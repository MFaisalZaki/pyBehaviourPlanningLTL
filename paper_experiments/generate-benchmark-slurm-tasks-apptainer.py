import argparse
import os
import pddlgym
import json


timelimit_map = {
    'fbi-ltl' : '00:30:00',
	'fbi-ltl-naive' : '00:30:00',
}   

def create_parser():
    parser = argparse.ArgumentParser(description='Planning over simulators runner.')
    parser.add_argument('--sandbox-dir', type=str, help='directory to dump the slurm logs')
    parser.add_argument('--apptainer-sif', type=str, help='Apptainer SIF file path', default='behaviour_planning_ltl.sif')
    return parser

def get_envs():
    return list(['puzznic', 'nasim', 'pandemic']) + list(filter(lambda e: 'PDDL' in e and not 'Test' in e, pddlgym.gym.envs.registry.keys())) # fixing the envs for now 

def get_problems_count(envname):
    if envname in ['puzznic'] : return (envname, 50)
    if envname in ['nasim'] :   return (envname, 18)
    if envname in ['pandemic']: return (envname, 7)
    return (envname, len(pddlgym.make(envname).env.problems))

def construct_run_cmd(args, taskdir, task):
    tmpdir_name = os.path.join('/app', 'sandbox-dump', 'runs', task["taskname"])
    sandbox_dir = os.path.join('/app', 'sandbox-dump')
    cmd = f'--taskfile {os.path.join(taskdir, task["taskname"]+'.json')}'
    apptainer_cmd = f"apptainer run --cleanenv --bind {args.sandbox_dir}:/app/sandbox-dump {args.apptainer_sif} {cmd}"
    return apptainer_cmd

def get_slurm_command(cmd, taskname, timelimt, memorylimit, slurmdumpdir):
    return f"""#!/bin/bash
#SBATCH --job-name={taskname}
#SBATCH -e {slurmdumpdir}/{taskname}.error
#SBATCH -o {slurmdumpdir}/{taskname}.output
#SBATCH --cpus-per-task=1
#SBATCH --mem={memorylimit}
#SBATCH --time={timelimt}

module load apptainer

{cmd}
"""

if __name__ == "__main__":
    args = create_parser().parse_args()
    tasksdir = os.path.join(args.sandbox_dir, 'tasksdir')
    slurmdumpdir = os.path.join(args.sandbox_dir, 'slurm-dumps')
    resultsdir = os.path.join(args.sandbox_dir, 'resultsdir')
    os.makedirs(resultsdir, exist_ok=True)
    os.makedirs(os.path.join(args.sandbox_dir, 'profiling'), exist_ok=True)
    os.makedirs(os.path.join(args.sandbox_dir, 'errors'), exist_ok=True)
    os.makedirs(os.path.join(args.sandbox_dir, 'runs'), exist_ok=True)
    os.makedirs(slurmdumpdir, exist_ok=True)
    os.makedirs(tasksdir, exist_ok=True)

    # for statistics
    # count_domain_map = defaultdict(list)
    # for domain, count in map(lambda e: get_problems_count(e), get_envs()):
    #     if not 'PDDL' in domain: continue
    #     if count == 0: continue
    #     count_domain_map[domain].append(count)
    # # {k: sum(v) for k, v in count_domain_map.items()}
    # pass

    kvalues = [1, 2, 5, 10, 100, 1000]
    planners = ['fbi-ltl', 'fbi-ltl-naive']

    tasks = []
    for envname, count in list(map(lambda e: get_problems_count(e), get_envs())):
        for i in range(count):
            for k in kvalues:
                for planner in planners:
                    if k == 1 and not 'naive' in planner: continue
                    taskname = f"{k}-{envname}-{i}-{planner}"
                    rundir = os.path.join(args.sandbox_dir, 'runs', taskname)
                    task = {
                        'envname': envname,
                        'index': i,
                        'planner': planner,
                        'k': k,
                        'rundir': rundir,
                        'outputdir': resultsdir,
                        'taskname': taskname,
                        'errordir': os.path.join(args.sandbox_dir, 'errors'),
                    }
                    tasks.append(task)
    
    # dump tasks to json files.
    for task in tasks:
        taskfile = os.path.join(tasksdir, task['taskname'] + '.json')
        with open(taskfile, 'w') as f:
            json.dump(task, f, indent=4)

    for idx, (task, cmd) in enumerate(list(map(lambda task: (task, construct_run_cmd(args, tasksdir, task)), tasks))):
        slurm_cmd = get_slurm_command(cmd, task['taskname'], timelimit_map.get(task['planner'], '00:30:00'), '16G', slurmdumpdir)
        with open(os.path.join(slurmdumpdir, f"{task['taskname']}.sh"), 'w') as f:
            f.write(slurm_cmd)

    print(f"Generated {len(tasks)} tasks under {tasksdir} and slurm scripts under {slurmdumpdir}")