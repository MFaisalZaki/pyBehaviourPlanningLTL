import os
import json
import statistics
import argparse

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from scipy import stats
from itertools import combinations, chain
from collections import defaultdict, Counter
from copy import deepcopy
from utilities import getkeyvalue

import os

TIMEOUT_LIMIT = 1800  # seconds

# Keys are the planner tags run-benchmark.py records in each results file.
planner_name_map = {
    'symk': r'$\mathrm{SymK}$',
    'fi-bc': r'$\mathrm{FI_{BDC}}$',
    'fbi-smt': r'$\mathrm{FBI_{SMT}}$',
    'fbi-smt-naive': r'$\mathrm{FBI_{SMT}^{naive}}$',
    'fbi-ltl': r'$\mathrm{FBI_{LTLf}}$',
    'fbi-ltl-naive': r'$\mathrm{FBI_{LTLf}^{naive}}$'
}


color_map = {
    r'$\mathrm{FBI_{SMT}}$':         '#1f77b4',  # blue
    r'$\mathrm{FBI_{SMT}^{naive}}$': '#d62728',  # red
    r'$\mathrm{FBI_{LTLf}}$':         '#1f77b4',  # blue
    r'$\mathrm{FBI_{LTLf}^{naive}}$': '#d62728',  # red
    r'$\mathrm{FI_{BDC}}$':          '#2ca02c',  # green
    r'$\mathrm{SymK}$':              '#9467bd',  # purple
}

plt.rcParams.update({
    'font.size': 16,
    'axes.titlesize': 16,
    'axes.labelsize': 16,
    'xtick.labelsize': 16,
    'ytick.labelsize': 16,
    'legend.fontsize': 16,
    'figure.titlesize': 16,
    'mathtext.default': 'regular',
    'font.family': 'serif',
    'mathtext.fontset': 'cm'
})

def arg_parser():
    parser = argparse.ArgumentParser(description="Generate SLURM tasks for running experiments.")
    parser.add_argument('--sandbox-dir', type=str, required=True, help='Path to the task file.')
    parser.add_argument('--outputdir', type=str, required=True, help='Directory to store output files.')
    return parser

def parse_filename(taskfilename):
    """Split a task name of the form <k>-<envname>-<index>-<planner>.

    generate-benchmark-slurm-tasks.py builds that name and run-benchmark.py appends
    -results.json to it, so the parts are hyphen-separated, and the planner tag is matched
    longest-first because 'fbi-ltl' is a prefix of 'fbi-ltl-naive'.
    """
    name = os.path.basename(taskfilename)
    for suffix in ('-results.json', '.json', '.error', '.output'):
        if name.endswith(suffix):
            name = name[: -len(suffix)]
            break

    planner = next(
        (p for p in sorted(planner_name_map, key=len, reverse=True) if name.endswith(f'-{p}')),
        None,
    )
    assert planner is not None, f"No known planner tag in {taskfilename}"
    name = name[: -(len(planner) + 1)]

    k, rest = name.split('-', 1)
    domain, instance = rest.rsplit('-', 1)

    return {
        'q': 1.0,
        'k': int(k),
        'domain': domain.replace('-v0', ''),
        'instance': instance,
        'planner': planner
    }

def read_raw_results(resultsdir):
    ret_results = list()
    unsolved_tasks = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for file in map(lambda x: os.path.join(resultsdir, x), os.listdir(resultsdir)):
        if not os.path.basename(file).endswith('.json'): continue
        with open(file, 'r') as f:
            data = json.load(f)
        
        # Read the schema run-benchmark.py actually writes: plans and total-time-seconds at
        # the top level, everything else under info. Taking these from the file rather than
        # from its name keeps the reader independent of the task naming convention.
        info = data.get('info', {})
        k_value = info.get('k')
        plans   = data.get('plans')
        execution_time = data.get('total-time-seconds')
        planner = info.get('tag', info.get('planner'))
        domain  = info.get('domain')
        instance = info.get('problem')
        q        = info.get('q', 1.0)
        file_key_instance = (q, k_value, domain, instance)

        # Skip tasks that are not comparable: no plans key, fewer plans than the k asked
        # for (the paper counts those as unsolved), or no recorded execution time.
        if k_value is None or plans is None or execution_time in (None, 0):
            continue
        if len(plans) < k_value:
            continue

        _processed_entry = {
            'q': q,
            'k': k_value,
            'domain': domain,
            'instance': instance,
            'planner': planner,
            'plans': [] if plans is None else plans,
            'behaviour-count': getkeyvalue(data, 'behaviour-count'),
            'execution-time': execution_time,
            'file-instance-key': file_key_instance
        }
        ret_results.append(_processed_entry)
    return ret_results

def generate_summary_tables(raw_results):
    q_values      = set(e['q'] for e in deepcopy(raw_results))
    k_values      = set(e['k'] for e in deepcopy(raw_results))
    planners_tags = set(e['planner'] for e in deepcopy(raw_results))

    # The return table should have the following structure.
    # q, k, (coverage) planners, (execution time) planners (common instance), (behaviour count) planners

    _coverage_details = defaultdict(lambda: defaultdict(dict))
    _behaviour_count_details = defaultdict(lambda: defaultdict(dict))
    _execution_time_details = defaultdict(lambda: defaultdict(dict))
    _planner_details = defaultdict(lambda: defaultdict(dict))

    # Remove entries that did not solve at least k plans.
    _coverage_values = Counter((e['q'], e['k'], e['planner']) for e in filter(lambda e: (len(e['plans']) >= e['k']), raw_results))

    for q in sorted(q_values):
        print(f"Processing q={q} ...")
        for k in sorted(k_values):
            print(f"  Processing k={k} ...")
            # do these results per pairs.
            for i in range(2, len(planners_tags)+1):
                for planners in combinations(planners_tags, i):
                    _planner_details[q][k] = {planner: list(filter(lambda x: x['q'] == q and x['k'] == k and len(x['plans']) >= k and x['planner'] == planner, deepcopy(raw_results))) for planner in planners}

                    # # del the plans to save space. 
                    for planner in planners:
                        for entry in _planner_details[q][k][planner]:
                            if not 'plans' in entry: continue
                            entry['plans'] = []

                    planners_results = {planner: list(filter(lambda x: x['q'] == q and x['k'] == k and len(x['plans']) >= k and x['planner'] == planner, raw_results)) for planner in planners}
                    planners_key = '-PLANNER-'.join(planners_results.keys())
                    # Step 1 compute coverage by counting the number of instances solved by each planner
                    _coverage_details[q][k][planners_key] = {p:_coverage_values[(q,k,p)] for p in planners}

                    _execution_time_details[q][k][planners_key]   = {}
                    _execution_time_details[q][k][planners_key] |= {
                        f'{planner}-mean': f"{round(statistics.mean([e['execution-time'] for e in planners_results[planner]]), 3)/60}" if len([e['execution-time'] for e in planners_results[planner]]) > 2 else -1 for planner in planners 
                    }
                    _execution_time_details[q][k][planners_key] |= {
                        f'{planner}-std': f"{round(statistics.stdev([e['execution-time'] for e in planners_results[planner]]), 3)/60}" if len([e['execution-time'] for e in planners_results[planner]]) > 2 else -1 for planner in planners
                    }
                    _execution_time_details[q][k][planners_key] |= {
                        f'{planner}-max': f"{round(max([e['execution-time'] for e in planners_results[planner]]), 3)/60}" if len([e['execution-time'] for e in planners_results[planner]]) > 2 else -1 for planner in planners
                    }
                    _execution_time_details[q][k][planners_key] |= {
                        f'{planner}-min': f"{round(min([e['execution-time'] for e in planners_results[planner]]), 3)/60}" if len([e['execution-time'] for e in planners_results[planner]]) > 2 else -1 for planner in planners
                    }

                    common_instances_per_planner = [set( e['file-instance-key'] for e in filter(lambda x: x['q'] == q and x['k'] == k and len(x['plans']) >= k and x['planner'] == planner, raw_results)) for planner in planners]
                    common_instances_per_planner = set.intersection(*common_instances_per_planner)

                    fitlered_planners_results = {
                        planner: sorted(filter(lambda x: x['q'] == q and x['k'] == k and len(x['plans']) >= k  and x['planner'] == planner and x['file-instance-key'] in common_instances_per_planner, raw_results), key = lambda x: f"{x['domain']}-{x['instance']}") for planner in planners
                    }

                    _behaviour_count_details[q][k][planners_key] = {}
                    _behaviour_count_details[q][k][planners_key] |= {
                        f'{planner}': sum([e['behaviour-count'] for e in fitlered_planners_results[planner]]) for planner in planners
                    }

                    # compute statistical significance.
                    bc_values = [[e['behaviour-count'] for e in fitlered_planners_results[planner]] for planner in fitlered_planners_results.keys()]
                    p_value = round(stats.ttest_rel(*bc_values).pvalue, 3) if len(planners) == 2 else round(stats.f_oneway(*bc_values).pvalue, 3)
                    
                    _behaviour_count_details[q][k][planners_key] |= {
                        'common-instances-count': len(common_instances_per_planner),
                        'common-instances': [f'{e["domain"]}-{e["instance"]}' for e in sorted(filter(lambda x: x['q'] == q and x['k'] == k and x['planner'] == planners[0] and x['file-instance-key'] in common_instances_per_planner, raw_results), key = lambda x: f"{x['domain']}-{x['instance']}")],
                        'p-value': str(p_value),
                        'statistical-test': 'ttest' if len(planners) == 2 else 'anova',
                        'is-significant': str(p_value < 0.05),
                        'raw-values': {
                            planner: [e['behaviour-count'] for e in fitlered_planners_results[planner]] for planner in planners
                        }

                    }


    return {
        'coverage': _coverage_details,
        'behaviour-count': _behaviour_count_details,
        'execution-time': _execution_time_details,
        'planner-details': _planner_details,
        # '_per_domain_coverage': _per_domain_coverage
    }


def generate_plots(resutls, dumpdir):
    os.makedirs(dumpdir, exist_ok=True)

    # step one plot violin's for behaviour count.
    # This one is tricky we need to plot the common instances not the whole thing.
    # for now let's plot them all to get the code working and then we can refine it later.
    planner_names = set()
    for q, q_values in resutls['planner-details'].items():
        planners_groups = defaultdict(list)
        for k, k_values in q_values.items():
            if k in [1, 1000]: continue

            planner_names.update(set(planner_name_map[planner] for planner in k_values.keys()))
            
            common_instances_per_planner = [set( f"{e['domain']}-{e['instance']}" for e in filter(lambda x: x['q'] == q and x['k'] == k and x['planner'] == planner, chain.from_iterable(k_values.values()))) for planner in k_values.keys()]
            common_instances_per_planner = set.intersection(*common_instances_per_planner)
            
            filterd_details = deepcopy(k_values)
            for planner in k_values.keys():
                filterd_details[planner] = list(filter(lambda x: f"{x['domain']}-{x['instance']}" in common_instances_per_planner, k_values[planner]))

            planners_groups[f'k={k}'] = list(chain.from_iterable([(planner_name_map[planner], d['behaviour-count']) for d in details] for planner, details in filterd_details.items()))

        sorted_order = sorted(planner_names)
        if len(planners_groups) == 0: continue
        # squeeze=False keeps axes 2-D even for a single k, where subplots would otherwise
        # hand back a bare Axes that cannot be zipped over.
        fig, axes = plt.subplots(1, len(planners_groups), figsize=(20, 5), sharey=False, squeeze=False)
        axes = axes.flatten()
        # Plot each group in a subplot
        for ax, (group_name, planners) in zip(axes, planners_groups.items()):
            df = pd.DataFrame(planners, columns=['Planner', 'Value'])
            _sorted_order = [p for p in sorted_order if p in set(e[0] for e in planners)]
            sns.violinplot(x='Planner', y='Value', data=df, ax=ax, palette=color_map, order=_sorted_order, cut=0, inner='box')
            ax.set_title(group_name, fontsize=25)
            ax.set_xlabel('')
            ax.grid(True)
            # Adjust x-axis labels to prevent overlapping
            ax.tick_params(axis='x', labelsize=20)
            ax.tick_params(axis='y', labelsize=25)
            plt.setp(ax.get_xticklabels(), ha='center')

        # Styling
        axes[0].set_ylabel("Behaviour diversity count", fontsize=23)
        for ax in axes[1:]:
            ax.set_ylabel("")

        plt.tight_layout()
        plt.savefig(os.path.join(dumpdir, f'violin-bdc-{q}-{k}.pdf'), bbox_inches='tight', dpi=600)

        # Additional layout: pages of 2x2 subplots (up to 4 groups per figure)
        grouped_planners = list(planners_groups.items())
        for page_idx in range(0, len(grouped_planners), 4):
            page_groups = grouped_planners[page_idx:page_idx + 4]
            fig, axes = plt.subplots(2, 2, figsize=(20, 14), sharey=False)
            axes = axes.flatten()

            for ax_idx, (ax, (group_name, planners)) in enumerate(zip(axes, page_groups)):
                df = pd.DataFrame(planners, columns=['Planner', 'Value'])
                _sorted_order = [p for p in sorted_order if p in set(e[0] for e in planners)]
                sns.violinplot(x='Planner', y='Value', data=df, ax=ax, palette=color_map, order=_sorted_order, cut=0, inner='box')
                ax.set_title(group_name, fontsize=25)
                ax.set_xlabel('')
                ax.grid(True)
                ax.tick_params(axis='x', labelsize=25)
                ax.tick_params(axis='y', labelsize=25)
                plt.setp(ax.get_xticklabels(), ha='center')

                if ax_idx % 2 == 0:
                    ax.set_ylabel("Behaviour diversity count", fontsize=25)
                else:
                    ax.set_ylabel("")

            for ax in axes[len(page_groups):]:
                ax.set_visible(False)

            plt.tight_layout()
            plt.savefig(os.path.join(dumpdir, f'violin-bdc-{q}-page-{(page_idx // 4) + 1}.pdf'), bbox_inches='tight', dpi=600)
            plt.close(fig)

def remove_noisy_entries(raw_results):
    # these instances are buggy for some reason.
    to_remove_instances = set()
    to_remove_instances.add((1.0, "nasim", 12))
    cleaned_results = list(filter(lambda x: (x['q'], x['domain'], x['instance']) not in to_remove_instances, raw_results))
    return cleaned_results

def extract_task_details(taskfilename):
    _details = parse_filename(taskfilename)
    return (_details['q'], _details['k'], _details['domain'], _details['instance'])

def analyse_limitsouts(slurm_dumps, raw_results):
    limits_outs = defaultdict(lambda: defaultdict(list))
    planners_tags = set(e['planner'] for e in raw_results)
    _ret_entries = list()
    for error_file in map(lambda e: os.path.join(slurm_dumps, e), filter(lambda e: e.endswith('.error'), os.listdir(slurm_dumps))):
        with open(error_file, 'r') as f:
            data = f.read().lower()
        planner_name = next(filter(lambda p: f'{p}.error' in error_file, planners_tags), None)
        assert planner_name is not None, f"Planner name not found in error file: {error_file}"
        _is_memory_out = "oom killed" in data
        _is_time_out   = "time limit" in data
        _problem_not_solved = 'validation_fail_reason' in data
        _parse_error = 'ParseException: Expected'.lower() in data

        if not _is_memory_out and not _is_time_out and not _problem_not_solved and not _parse_error: continue
        _task_details = extract_task_details(os.path.basename(error_file).replace(f'-{planner_name}.error', ''))

        _key = None
        if _is_memory_out:
            _key = 'memoryout'
        elif _is_time_out:
            _key = 'timeout'
        elif _problem_not_solved:
            _key = 'no-plan-found-error'
        elif _parse_error:
            _key = 'pddl-error'

        limits_outs[_key][planner_name].append(_task_details)
        _processed_entry = {
            'q': _task_details[0],
            'k': _task_details[1],
            'domain': _task_details[2],
            'instance': _task_details[3],
            'planner': planner_name,
            'plans': [],
            'behaviour-count': 0,
            'execution-time': TIMEOUT_LIMIT,
            'file-instance-key': _task_details
        }
        _ret_entries.append(_processed_entry)
    
    q_values = sorted(set(e[0] for v in limits_outs.values() for planner_entries in v.values() for e in planner_entries))
    k_values = sorted(set(e[1] for v in limits_outs.values() for planner_entries in v.values() for e in planner_entries))

    ret_outs = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: defaultdict(int))))
    for limit_type in limits_outs.keys():
        for planner in planners_tags:
            _stats = Counter( (e[0], e[1]) for e in limits_outs[limit_type][planner] )
            for q in q_values:
                for k in k_values:
                    ret_outs[limit_type][q][k][planner] = _stats[(q,k)]
    return ret_outs, _ret_entries

def analyze_errors(errorsdir, planners_tags):
    error_details = defaultdict(list)
    _ret_entries = list()
    for error_file in map(lambda e: os.path.join(errorsdir, e), filter(lambda e: e.endswith('_error.log'), os.listdir(errorsdir))):
        with open(error_file, 'r') as f:
            data = f.read().lower()
        # Skip the validation_fail_reason since it is already handled in the limits out analysis.
        if 'validation_fail_reason' in data: continue
       
       
        planner_name = next(filter(lambda p: f'{p}_error.log' in error_file, planners_tags), None)
        assert planner_name is not None, f"Planner name not found in error file: {error_file}"
        _task_details = extract_task_details(os.path.basename(error_file).replace(f'-{planner_name}_error.log', ''))
        error_details[planner_name].append({
            'task-details': _task_details,
            'error-message': data
        })
        _processed_entry = {
            'q': _task_details[0],
            'k': _task_details[1],
            'domain': _task_details[2],
            'instance': _task_details[3],
            'planner': planner_name,
            'plans': [],
            'behaviour-count': 0,
            'execution-time': TIMEOUT_LIMIT,
            'file-instance-key': _task_details
        }
        _ret_entries.append(_processed_entry)
    
    q_values = sorted(set(e['task-details'][0] for v in error_details.values() for e in v))
    k_values = sorted(set(e['task-details'][1] for v in error_details.values() for e in v))
    ret_errors = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: defaultdict(int))))
    for planner in planners_tags:
        _stats = Counter((e['task-details'][0], e['task-details'][1]) for e in error_details[planner])
        for q in q_values:
            for k in k_values:
                ret_errors[planner][q][k] = _stats[(q,k)]
    
    return {'errors': ret_errors}, _ret_entries

def do_sanity_check(raw_results, results):
    planners_tags = set(e['planner'] for e in raw_results)
    q_values = set(e['q'] for e in raw_results)
    k_values = set(e['k'] for e in raw_results)

    instance_count_details = defaultdict(lambda: defaultdict(lambda: defaultdict(int)))

    # for q in q_values:
    #     for k in k_values:
    #         for planner in planners_tags:
    #             ran_instance_count = 0
    #             ran_instance_count += len(results['planner-details'][q][k][planner])
    #             ran_instance_count += results['timeout'][q][k][planner] if 'timeout' in results else 0
    #             ran_instance_count += results['memoryout'][q][k][planner] if 'memoryout' in results else 0
    #             # ran_instance_count += results['errors'][planner][q][k] if 'errors' in results else 0
    #             # ran_instance_count += len(results['unsolved-tasks'][q][k][planner]) if 'unsolved-tasks' in results else 0
    #             instance_count_details[q][k][planner] = ran_instance_count

    return True

def remove_wrong_duplicates(raw_results):
    # There are some cases, were their is a valid results file but also may have a timeout/memoryout.
    # this may happen if the solve function for the dev is not commented and this will make slurm try to solve the
    # problem twice.
    to_remove_entries = list()
    for file_key, _ in filter(lambda e: e[1] > 2, Counter(e['file-instance-key'] for e in raw_results).items()):
        to_remove_entries.extend(filter(lambda e: e['file-instance-key'] == file_key and len(e['plans']) == 0, raw_results))
    cleaned_results = list(filter(lambda x: x not in to_remove_entries, raw_results))
    return cleaned_results

def main():
    args = arg_parser().parse_args()
    resultsdir = os.path.join(args.sandbox_dir, 'resultsdir')
    outputdir = args.outputdir
    os.makedirs(outputdir, exist_ok=True)

    raw_results = read_raw_results(resultsdir)
    raw_results = remove_noisy_entries(raw_results)
    stats_table = generate_summary_tables(deepcopy(raw_results))
    with open(os.path.join(outputdir, 'summary_tables.json'), 'w') as f:
        json.dump(stats_table, f, indent=4)

    # now generate stats per domain.
    perdomain_stats = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
    for domain in set(e['domain'] for e in raw_results):
        _domains_stats_table = generate_summary_tables(list(filter(lambda e: e['domain'] == domain, deepcopy(raw_results))))
        perdomain_stats[domain] = _domains_stats_table
    
    with open(os.path.join(outputdir, 'perdomain_summary_tables.json'), 'w') as f:
        json.dump(perdomain_stats, f, indent=4)
    pass

    generate_plots(stats_table, os.path.join(outputdir, 'plots'))

    # outs_results, timeout_entries = analyse_limitsouts(slurmdumps, deepcopy(raw_results))
    # analyse_errors, error_entries = analyze_errors(errorsdir, set(e['planner'] for e in raw_results))
    # all_raw_results = remove_wrong_duplicates(raw_results)
    
    # # all_raw_results = raw_results + timeout_entries + error_entries
    
    # 
    
    # # Do a sanity check to ensure that we accounted for all instances.
    # assert do_sanity_check(raw_results, stats_table | unsolved_tasks | outs_results | analyse_errors), "Sanity check failed!"
    
    pass
    

    
    pass



if __name__ == "__main__":
    main()