import argparse
import os
import pddlgym
import json

from collections import defaultdict

timelimit_map = {
    'fbi-ltl' : '00:30:00',
	'fbi-ltl-naive' : '00:30:00',
}   


def dump_tasks_summary(planningtasksinfo, dumpfiledir):
    from collections import defaultdict
    instances_details = list(map(lambda e: e.replace('(', '').replace(')', '').replace(' ', '').split(','), planningtasksinfo))

    instances_by_domain = defaultdict(lambda: defaultdict(list))
    for year, domain, instance_id in instances_details:
        instances_by_domain[year][domain].append(instance_id)

    year_keys = sorted(instances_by_domain.keys(), key=lambda x: (x is None, x))
    domain_keys = sorted({domain for year in instances_by_domain for domain in instances_by_domain[year]})

    file_header = ['Year, Domain, NumInstances, InstanceIDs']

    for year in year_keys:
        for domain in domain_keys:
            instance_ids = instances_by_domain[year].get(domain, [])
            num_instances = len(instance_ids)
            if num_instances > 0:
                instance_ids_str = ' '.join(instance_ids)
                file_header.append(f"{year}, {domain}, {num_instances}, {instance_ids_str}")

    with open(dumpfiledir, 'w') as f:
        for line in file_header:
            f.write(line + '\n')

def create_parser():
    parser = argparse.ArgumentParser(description='Planning over simulators runner.')
    parser.add_argument('--sandbox-dir', type=str, help='directory to dump the slurm logs')
    parser.add_argument('--venv-dir', type=str, help='virtual env directory')
    parser.add_argument('--use-conda', action='store_true', help='Whether to use conda environment activation in the SLURM scripts.')
    parser.add_argument('--conda-name', type=str, default='behaviour_planning_smt', help='Name of the conda environment to activate if --use-conda is set.')
    return parser

def get_envs():
    return list(['puzznic', 'nasim', 'pandemic']) + list(filter(lambda e: 'PDDL' in e and not 'Test' in e, pddlgym.gym.envs.registry.keys())) # fixing the envs for now 

def get_problems_count(envname):
    if envname in ['puzznic'] : return (envname, 50)
    if envname in ['nasim'] :   return (envname, 18)
    if envname in ['pandemic']: return (envname, 7)
    return (envname, len(pddlgym.make(envname).env.problems))

def construct_run_cmd(args, taskdir, task, use_conda, conda_name):
    runner_file = os.path.join(os.path.dirname(__file__), 'run-benchmark.py')
    
    cmd = []
    if use_conda:
        cmd.append(f'conda init')
        cmd.append(f'conda activate {conda_name}')
        cmd.append(f'mkdir -p {task["rundir"]} && cd {task["rundir"]}')
        cmd.append(f"python {runner_file} --taskfile {os.path.join(taskdir, task["taskname"]+'.json')} ")
        cmd.append(f"conda deactivate")
    else:
        cmd = ['source ' + os.path.join(args.venv_dir, 'bin', 'activate') if args.venv_dir else '']
        cmd.append(f'mkdir -p {task["rundir"]} && cd {task["rundir"]} && ')
        cmd.append(f"python {runner_file} --taskfile {os.path.join(taskdir, task["taskname"]+'.json')} ")
        cmd.append(f"deactivate" if args.venv_dir else '')
    return ' && '.join(cmd)

def get_slurm_command(cmd, taskname, timelimt, memorylimit, slurmdumpdir):
    return f"""#!/bin/bash
#SBATCH --job-name={taskname}
#SBATCH -e {slurmdumpdir}/{taskname}.error
#SBATCH -o {slurmdumpdir}/{taskname}.output
#SBATCH --cpus-per-task=1
#SBATCH --mem={memorylimit}
#SBATCH --time={timelimt}

source ~/.bash_profile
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
    taskinfo = set()
    for task in tasks:
        taskfile = os.path.join(tasksdir, task['taskname'] + '.json')
        with open(taskfile, 'w') as f:
            json.dump(task, f, indent=4)
            taskinfo.add(f"(None, {task['envname']}, {task['index']})")
    
    dump_tasks_summary(taskinfo, os.path.join(slurmdumpdir, '..', f'simulator-tasks-summary.csv'))
    
    for idx, (task, cmd) in enumerate(list(map(lambda task: (task, construct_run_cmd(args, tasksdir, task, args.use_conda, args.conda_name)), tasks))):
        slurm_cmd = get_slurm_command(cmd, task['taskname'], timelimit_map.get(task['planner'], '00:30:00'), '16G', slurmdumpdir)
        with open(os.path.join(slurmdumpdir, f"{task['taskname']}.sh"), 'w') as f:
            f.write(slurm_cmd)

    print(f"Generated {len(tasks)} tasks under {tasksdir} and slurm scripts under {slurmdumpdir}")