
import os
import json
from collections import defaultdict
from itertools import combinations
import numpy as np
from scipy import stats


k_range = [2, 5, 10, 100, 1000]

def compute_bc(plans, k):
    return len(set(map(lambda b: b[-1], plans[:k]))) if k <= len(plans) else 0

def searlise_dict(results):
    raw_details = set()
    for env, envdetails in results.items():
        for k, kdetails in envdetails.items():
            for tag, behaviour_count in kdetails.items():
                raw_details.add((k, tag, env, behaviour_count))
    return raw_details


def compute_coverage(results):
    raw_details = searlise_dict(results)
    # remove unsolved problems
    raw_details = list(filter(lambda o: o[3] > 0, raw_details))
    planners = sorted(set(map(lambda o:o[1], raw_details)))
    rows = [f'k, {" , ".join(planners)}']
    for k in sorted(set(map(lambda o: o[0], raw_details))):
        coverage = " , ".join(map(str, [len(list(filter(lambda o: o[0] == k and o[1] == planner, raw_details))) for planner in planners]))
        rows.append(f'{k}, {coverage}')
    return '\n'.join(rows)

def compute_behaviour_count(results):
    raw_details = searlise_dict(results)
    raw_details = list(filter(lambda o: o[3] > 0, raw_details))
    planners = sorted(set(map(lambda o:o[1], raw_details)))
    rows = [f'k, CI, {" , ".join(planners)}, pvalue']
    for k in sorted(set(map(lambda o: o[0], raw_details))):
        # first get entries for k == 2.
        k_raw_details = list(filter(lambda o: o[0] == k, raw_details))
        planners_raw_solved = []
        for planner in planners:
            planners_raw_solved.append(list(filter(lambda o: o[0] == k and o[1] == planner, k_raw_details)))

        common_instances = set.intersection(*[set([o[2] for o in planner_raw]) for planner_raw in planners_raw_solved])
        planners_common_raw_solved = []
        for planner_raw_solved in planners_raw_solved:
            planners_common_raw_solved.append(list(filter(lambda o: o[2] in common_instances, planner_raw_solved)))

        # we need to compute statistical significance.
        statstical_raw_results = [list(map(lambda oo: oo[-1], filter(lambda o: o[2] in common_instances, planner_raw_solved))) for planner_raw_solved in planners_raw_solved]


        behaviour_count = " , ".join(map(str,[sum(map(lambda o:o[-1], planner_raw)) for planner_raw in planners_common_raw_solved]))
        rows.append(f'{k}, {len(common_instances)}, {behaviour_count}, {str(stats.ttest_rel(*statstical_raw_results).pvalue)}')
    
    return '\n'.join(rows)

def read_results(directory):
    ret_results = defaultdict(dict)
    # for every file in the directory
    for filename in os.listdir(directory):
        filepath = os.path.join(directory, filename)
        if not filepath.endswith('.json'): continue
        # open the file
        with open(filepath, 'r') as f:
            # parse the json
            data = json.load(f)
            if not data['env'] in ret_results: ret_results[data['env']] = defaultdict(dict)
            if not data['index'] in ret_results[data['env']]: ret_results[data['env']][data['index']] = defaultdict(dict)
            ret_results[data['env']][data['index']][data['tag']] = len(set(map(lambda b: b[-1], data['plan'])))
    return ret_results


resultsdir = os.path.join(os.path.dirname(__file__), '..', 'sandbox-dump-default', 'results')
dumpresultsdir = os.path.join(os.path.dirname(__file__), '..', 'sandbox-dump-default', 'summarised-results')
os.makedirs(dumpresultsdir, exist_ok=True)

results = read_results(resultsdir)






# serialse the results.
diverse_planner = []
for game, game_results in results.items():
    for level, level_results in game_results.items():
        if len(level_results) < 2: continue
        for planner, planner_results in level_results.items():
            diverse_planner.append((game, level+1, planner, planner_results))
diverse_planner = sorted(diverse_planner, key=lambda o:o[1])

with open(os.path.join(dumpresultsdir, 'scores.csv'), 'w') as f:
    f.write('\n'.join(['game,level,planner,solutions'] + [','.join(map(str, entry)) for entry in diverse_planner]))
    
pass

# k_coverage = compute_coverage(results)
# # dump coverage to csv file
# with open(os.path.join(dumpresultsdir, 'coverage.csv'), 'w') as f:
#     f.write(k_coverage)

# behaviour_count = compute_behaviour_count(results)
# with open(os.path.join(dumpresultsdir, 'behaviour_count.csv'), 'w') as f:
#     f.write(behaviour_count)

pass
 