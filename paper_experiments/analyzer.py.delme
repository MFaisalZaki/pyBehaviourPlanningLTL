
import os
import json
from collections import defaultdict
from itertools import combinations

def read_results(directory):
    results = []
    # for every file in the directory
    for filename in os.listdir(directory):
        filepath = os.path.join(directory, filename)
        #k_plans = int(filename.split('_')[-1].replace('.json',''))
        # open the file
        with open(filepath, 'r') as f:
            # parse the json
            data = json.load(f)
            k_plans = data['k-plans']
            data['k'] = k_plans
            data['solved'] = len(set(map(lambda p: f'{p[0]}-{p[1]}', data['plan']))) == k_plans
            results.append(data)
    return results

def remove_unsolved_domains(results):
    return [r for r in results if r['solved']]

def behaviour_count(plans):
    return len(set(map(lambda p: p[1], plans)))

def cluster_results(results):
    planners = set()
    kvalues = set()
    clustered_results = defaultdict(dict)
    for r in results:
        bspace_cfg = ' & '.join([f'{k}-{v}' for k,v in r['dims'].items()])
        if not bspace_cfg in clustered_results: clustered_results[bspace_cfg] = defaultdict(dict)
        if not r['k'] in clustered_results[bspace_cfg]: clustered_results[bspace_cfg][r['k']] = defaultdict(dict)
        if not r['planner'] in clustered_results[bspace_cfg][r['k']]: 
            clustered_results[bspace_cfg][r['k']][r['planner']] = defaultdict(dict)
            clustered_results[bspace_cfg][r['k']][r['planner']]['domains'] = [] # This is a tuple to two: domain-index, behaviour count

        clustered_results[bspace_cfg][r['k']][r['planner']]['domains'].append((f"{r['env']}-{r['index']}", behaviour_count(r['plan'])))
        planners.add(r['planner'])
        kvalues.add(r['k'])

    # Create empty entries for missing planners.
    for bspace_cfg in clustered_results:
        for k in kvalues:
            if not k in clustered_results[bspace_cfg]: clustered_results[bspace_cfg][k] = defaultdict(dict)
            for planner in planners:
                if not planner in clustered_results[bspace_cfg][k]: 
                    clustered_results[bspace_cfg][k][planner] = defaultdict(dict)
                    clustered_results[bspace_cfg][k][planner]['domains'] = []

    return clustered_results

def compute_behaviour_count_common(clustered_results, plannerslist):
    sorted_planners = sorted(plannerslist)
    header = [f'dim, k, common-domains, {", ".join(sorted_planners)}']
    for bspace_cfg in clustered_results:
        for k in clustered_results[bspace_cfg]:
            common_domains = set.intersection(*[set([domain for domain, _ in clustered_results[bspace_cfg][k][planner]['domains']]) for planner in plannerslist])
            if len(common_domains) == 0: continue
            planners_bc = []
            for planner in sorted_planners:
                planners_bc.append(str(sum([bc for domain, bc in clustered_results[bspace_cfg][k][planner]['domains'] if domain in common_domains])))
            
            header.append(f'{bspace_cfg}, {k}, {len(common_domains)}, {", ".join(planners_bc)}')

    return '\n'.join(header)


def summarise_clustered_results(clustered_results):
    ret_results = []
    # We need to compute the behaviour count for each planner for each k on its own.
    kvalues = set()
    planners = set()
    for bspace_cfg in clustered_results:
        for k in clustered_results[bspace_cfg]:
            for planner in clustered_results[bspace_cfg][k]:
                clustered_results[bspace_cfg][k][planner]['bc'] = sum([bc for _, bc in clustered_results[bspace_cfg][k][planner]['domains']])

                kvalues.add(k)
                planners.add(planner)

    header = ['dim, k, planner, solved-instances, bc']
    for bspace_cfg in clustered_results:
        for k in kvalues:
            for planner in planners:
                solved_instances = sum([bc == k for domain, bc in clustered_results[bspace_cfg][k][planner]['domains']])
                bc = clustered_results[bspace_cfg][k][planner]['bc']
                header.append(f'{bspace_cfg}, {k}, {planner}, {solved_instances}, {bc}')
    ret_results.append('\n'.join(header))

    # Now we need to compare behaviour count per two planners based on common domains.

    for combination in [comb for r in range(2, len(planners) + 1) for comb in combinations(planners, r)]:
        ret_results.append(compute_behaviour_count_common(clustered_results, combination))

    return ret_results

def dump_results(results, directory, prefix='results'):
    os.makedirs(directory, exist_ok=True)
    for i, result in enumerate(results):
        with open(os.path.join(directory, f'{prefix}_{i}.csv'), 'w') as f:
            f.write(result)
    pass

def group_per_domains(results):
    domains = defaultdict(dict)
    planners = set()
    kvalues = set()
    for r in results:
        if not r['env'] in domains: domains[r['env']] = defaultdict(dict)
        if not r['k'] in domains[r['env']]: domains[r['env']][r['k']] = defaultdict(dict)
        if not r['planner'] in domains[r['env']][r['k']]: domains[r['env']][r['k']][r['planner']] = []
        domains[r['env']][r['k']][r['planner']].append((r['index'], behaviour_count(r['plan'])))
        planners.add(r['planner'])
        kvalues.add(r['k'])
    
    # add the planners that are missing.
    for env in domains:
        for k in domains[env]:
            for planner in planners:
                if not planner in domains[env][k]: domains[env][k][planner] = []

    # Now we need to compute commulated behaviour count for each planner for each domain based on the common index.
    summarised_results =defaultdict(dict)
    for env, env_value in domains.items():
        summarised_results[env] = defaultdict(dict)
        for k, k_value in env_value.items():
            common_indices = set.intersection(*[set([index for index, _ in k_value[planner]]) for planner in planners])
            if len(common_indices) == 0: continue
            if not k in summarised_results[env]: summarised_results[env][k] = defaultdict(dict)
            for planner in planners:
                summarised_results[env][k][planner] = sum([bc for index, bc in k_value[planner] if index in common_indices])
            pass
        pass

    # Add the missing k values.
    for env in summarised_results:
        for k in kvalues:
            if not k in summarised_results[env]: summarised_results[env][k] = defaultdict(dict)
            for planner in planners:
                if not planner in summarised_results[env][k]: summarised_results[env][k][planner] = 0

    header = [f'env, k, {",".join(sorted(planners))}']
    for env in summarised_results:
        for k in sorted(kvalues):
            header.append(f'{env}, {k}, {", ".join(map(str, [summarised_results[env][k][planner] for planner in sorted(planners)]))}')

    return ['\n'.join(header)]



resultsdir = os.path.join(os.path.dirname(__file__), 'sandbox-dump', 'results')
dumpresultsdir = os.path.join(os.path.dirname(__file__), 'sandbox-dump', 'summarised_results')

results = read_results(resultsdir)
cleared_results = remove_unsolved_domains(results)
clustered_results = cluster_results(cleared_results)
summarised_clustered_results = summarise_clustered_results(clustered_results)
dump_results(summarised_clustered_results, dumpresultsdir)
dump_results(group_per_domains(results), dumpresultsdir, prefix='grouped_domains_results')
pass




# def summarise_results(r):
#     results_summary = defaultdict(dict)
#     for result in r:
#         if not result['k'] in results_summary: results_summary[result['k']] = defaultdict(dict)
#         if not result['planner'] in results_summary[result['k']]: results_summary[result['k']][result['planner']] = defaultdict(dict)
#         if not 'solved' in results_summary[result['k']][result['planner']]: results_summary[result['k']][result['planner']]['solved'] = []
#         if not 'bc' in results_summary[result['k']][result['planner']]: results_summary[result['k']][result['planner']]['bc'] = set()
#         results_summary[result['k']][result['planner']]['solved'].append(result['solved'])
#         if not result['solved']: continue
#         for plan, beh in result['plan']:
#             results_summary[result['k']][result['planner']]['bc'].add(beh)
#         pass
    
#     for k in results_summary:
#         for planner in results_summary[k]:
#             results_summary[k][planner]['solved'] = results_summary[k][planner]['solved'].count(True)
#             results_summary[k][planner]['bc'] = len(results_summary[k][planner]['bc'])
#     return results_summary    
#     pass

# def compute_common_behaviour_count(raw_results):
#     # For every k, planner, list the solved instances.
#     collected_domains = defaultdict(dict)
#     for r in raw_results:
#         if not r['k'] in collected_domains: collected_domains[r['k']] = defaultdict(dict)
#         if not r['planner'] in collected_domains[r['k']]: collected_domains[r['k']][r['planner']] = set()
#         if not r['solved']: continue
#         collected_domains[r['k']][r['planner']].add(f"{r['env']}-{r['index']}")

#     # Now for every k, we need to get the common solved instances.
#     common_domains_per_k = {}
#     for key, value in collected_domains.items():
#         common_domains = set.intersection(*[v for _, v in value.items()])
#         if len(common_domains) == 0: continue
#         common_domains_per_k[key] = common_domains
#         pass
    
#     # Now compute the behaviour count for each of these common domains.
#     common_behaviour_count = defaultdict(dict)
#     for k, _common_domains in common_domains_per_k.items():
#         for r in raw_results:
#             if not r['k'] == k: continue
#             domain = f"{r['env']}-{r['index']}"
#             if not domain in _common_domains: continue
#             if not k in common_behaviour_count: common_behaviour_count[k] = defaultdict(dict)
#             if not r['planner'] in common_behaviour_count[k]: common_behaviour_count[k][r['planner']] = []
#             common_behaviour_count[k][r['planner']].append(len(set(map(lambda p: p[1], r['plan']))))
#             pass
    
#     # now sum the behaviour counts.
#     for k in common_behaviour_count:
#         for planner in common_behaviour_count[k]:
#             common_behaviour_count[k][planner] = sum(common_behaviour_count[k][planner])



# summarised_results = summarise_results(results)
# common_behaviour_count = compute_common_behaviour_count(results)

# # dump the summarised results to a file
# # with open(os.path.join(resultsdir, '..', 'summarised_results.json'), 'w') as f:
# #     json.dump(summarised_results, f, indent=4)

# # now we need to serialise this data into a table.
# # k, planner, solved, bc
# kvalues = sorted(summarised_results.keys())
# planners = sorted(set([planner for k in summarised_results for planner in summarised_results[k]]))

# rows = ['k, planner, solved-instances, bc']
# for k in kvalues:
#     entry = []
#     for planner in planners:
#         rows.append(f'{k}, {planner}, {summarised_results[k][planner]["solved"]}, {summarised_results[k][planner]["bc"]}')
    

# # write this to a CSV.
# with open(os.path.join(resultsdir, '..', 'summarised_results.csv'), 'w') as f:
#     f.write('\n'.join(rows))



# pass