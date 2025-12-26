
import os
import json
from collections import defaultdict
from itertools import combinations
import numpy as np
from scipy import stats
import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd
from scipy.stats import ttest_ind


planner_name_map = {
    'iwk1-k': r'$\mathrm{FBI_{LTL}^{naive}}$',
    'iwk1-diverse': r'$\mathrm{FBI_{LTL}}$'
}

_key_map = {
    '$\\mathrm{FBI_{LTL}^{naive}}$': r'$\mathrm{FBI_{LTL}^{naive}}$',
    '$\\mathrm{FBI_{LTL}}$': r'$\mathrm{FBI_{LTL}}$'
}

color_map = {
    r'$\mathrm{FBI_{LTL}}$': '#1f77b4',  # blue
    r'$\mathrm{FBI_{LTL}^{naive}}$': '#d62728'  # brown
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

def read_results(directory):
    buggy_instances = ['puzznic-6']

    ret_results = []
    # for every file in the directory
    for filename in os.listdir(directory):
        filepath = os.path.join(directory, filename)
        if not filepath.endswith('.json'): continue
        # open the file
        with open(filepath, 'r') as f:
            # parse the json
            data = json.load(f)
            # This is buggy instance, skip it.
            if data['env'] in ['mfgrl']: continue
            if data['env'] == 'PDDLSearchAndRescueLevel4-v0' and data['index'] == 25 : continue
            # _env = 'PDDLGym' if 'PDDL' in data['env'] else data['env']
            # data['env'] = 'domain'
            _env = data['env']
            _env = 'all-domains'
            # if f"{data['env']}-{data['index']}" in buggy_instances: continue
            # if data['k-plans'] in [2]: continue
            # if len(data['plan']) < data['k-plans']: continue
            ret_results.append((planner_name_map[data['tag']], _env, f"{data['env']}-{data['index']}", data['k-plans'], len(set(map(lambda p: '->'.join(p), data['plan']))),  data['behaviour-count'], data['time_taken'])) 
    return ret_results

resultsdir = os.path.join(os.path.dirname(__file__), '..', 'sandbox-dump-default', 'results')
dumpresultsdir = os.path.join(os.path.dirname(__file__), '..', 'sandbox-dump-default', 'summarised-results')

# resultsdir = '/Users/mustafafaisal/Developer/pyBehaviourPlanningLTL/sandbox-single/results'
# dumpresultsdir = '/Users/mustafafaisal/Developer/pyBehaviourPlanningLTL/sandbox-single'


os.makedirs(dumpresultsdir, exist_ok=True)

results = read_results(resultsdir)

planners = set(map(lambda r: r[0], results))
envs = set(map(lambda r: r[1], results))
k_values = set(map(lambda r: r[3], results))
if 1 in k_values: k_values.remove(1)  # skip k=1 as it is not interesting
if 1000 in k_values: k_values.remove(1000)  # skip k=1000 as it is not interesting
pass

grouped_rows = []
for env in sorted(envs):
    planners_groups = {}
    samples_planners_groups = {}
    for k in sorted(k_values):
        all_planners_results = {planner:list(filter(lambda r: r[0] == planner and r[1] == env and r[3] == k and r[4] >= k, results)) for planner in planners}
        
        common_instances = set.intersection(*sorted([set(map(lambda r: r[2], planner_results)) for planner_results in all_planners_results.values()], key=lambda x: len(x), reverse=True))

        filtered_planners_results = {
            planner:(sorted(filter(lambda r: r[2] in common_instances, planner_results), key=lambda o: o[2]), len(all_planners_results[planner])) for planner, planner_results in all_planners_results.items()
        }

        assert len(set([len(v[0]) for v in filtered_planners_results.values()])) == 1, f"Different number of common instances for planners in {env} with k={k}: {[len(v[0]) for v in filtered_planners_results.values()]}"

        planners_groups[f'k={k}'] = filtered_planners_results

    rows = ['Domain, k, planner, coverage, common_instances, behaviour_count, satistical_significance, total execution_time']
    for key in planners_groups.keys():
        k = int(key.split('=')[1])
        values = sorted([
                            (
                                planner, 
                                str(sum(map(lambda o: o[-2], planners_groups[key][planner][0]))), 
                                str(len(list(map(lambda o: o[-2], planners_groups[key][planner][0])))), 
                                str(planners_groups[key][planner][1]),
                                list(map(lambda o: o[-2], sorted(planners_groups[key][planner][0], key=lambda o:o[2]))),
                                list(map(lambda o: o[-1], sorted(planners_groups[key][planner][0], key=lambda o:o[2])))
                            ) for planner in planners_groups[key].keys()
                        ], key=lambda o:o[0])
        
        samples_planners_groups[key] = {v[0]:v[-2] for v in values}
        
        # if int(values[2]) == 0: continue
        
        res = ttest_ind(values[0][-2], values[1][-2])
        # rows += [f"{env}, {k}, {planner}, {coverage}, {common_instances}, {behaviour_count}, {res.pvalue < 0.05}, {(round(sum(execution_time), 2)/int(common_instances))/60}" for planner, behaviour_count, common_instances, coverage, _, execution_time in values]

        rows += [f"{env}, {k}, {planner}, {coverage}, {common_instances}, {behaviour_count}, {res.pvalue < 0.05}, {(round(sum(execution_time), 2) / int(common_instances))/60}" for planner, behaviour_count, common_instances, coverage, _, execution_time in values if int(common_instances) > 0]
    
    with open(os.path.join(dumpresultsdir, f'{env}.csv'), 'w') as f:
        f.write('\n'.join(rows))
    
    grouped_rows.append('\n'.join(rows))
    # continue # skip plotting for now

    fig, axes = plt.subplots(1, 4, figsize=(20, 8), sharey=False)
    sorted_order = [r'$\mathrm{FBI_{LTL}^{naive}}$', r'$\mathrm{FBI_{LTL}}$']
    # Plot each group in a subplot
    
    for ax, (group_name, planners) in zip(axes, samples_planners_groups.items()):
        df = pd.DataFrame([(label, val) for label, values in planners.items() for val in values], columns=['Planner', 'Value'])
        sns.violinplot(x='Planner', y='Value', data=df, ax=ax, palette=color_map, order=sorted_order, cut=0, inner='box')
        ax.set_title(group_name, fontsize=25)
        ax.set_xlabel('')
        ax.grid(True)
        ax.tick_params(axis='x', labelsize=25)
        ax.tick_params(axis='y', labelsize=25)
        plt.setp(ax.get_xticklabels(), ha='center')

    # Styling
    axes[0].set_ylabel("Behaviour Diversity Count", fontsize=23)
    for ax in axes[1:]:
        ax.set_ylabel("")

    plt.tight_layout()
    plt.savefig(os.path.join(dumpresultsdir, f"{env}-k-{k}-grouped.pdf"), bbox_inches='tight', dpi=600)

    pass


    pass


# pass



# import pandas as pd


# pass

# all_results = os.path.join(dumpresultsdir, f'all_results.csv')
# with open(all_results, 'w') as f:
#     f.write('\n'.join(grouped_rows))

pass

# [3, 9, 4, 1, 1, 7, 1, 2, 3, 2, 1, 5, 4, 2, 8, 2, 4]
# [3, 9, 4, 1, 1, 7, 1, 2, 3, 2, 1, 5, 4, 2, 9, 2, 4]


# # serialse the results.
# diverse_planner = []
# for game, game_results in results.items():
#     for level, level_results in game_results.items():
#         if len(level_results) < 2: continue
#         for planner, planner_results in level_results.items():
#             diverse_planner.append((game, level+1, planner, planner_results))
# diverse_planner = sorted(diverse_planner, key=lambda o:o[1])

# with open(os.path.join(dumpresultsdir, 'scores.csv'), 'w') as f:
#     f.write('\n'.join(['game,level,planner,solutions'] + [','.join(map(str, entry)) for entry in diverse_planner]))
    
# pass

# # k_coverage = compute_coverage(results)
# # # dump coverage to csv file
# # with open(os.path.join(dumpresultsdir, 'coverage.csv'), 'w') as f:
# #     f.write(k_coverage)

# # behaviour_count = compute_behaviour_count(results)
# # with open(os.path.join(dumpresultsdir, 'behaviour_count.csv'), 'w') as f:
# #     f.write(behaviour_count)

pass
 