from collections import defaultdict
import pddlgym



env_list = []
for envname in filter(lambda e: 'PDDL' in e and not 'Test' in e, pddlgym.gym.envs.registry.keys()):
    env_list.append((envname, len(pddlgym.make(envname).env.problems)))

env_details = defaultdict(dict)
for envname, problem_count in env_list:
    objectslist = []
    print(f'checking env: {envname}')
    try:
        for i in range(problem_count):
            print(f'\tchecking problem: {i}')
            env = pddlgym.make(envname)
            env.env.fix_problem_index(i)
            init_state, info = env.reset()
            objectslist.append(init_state.objects)
        env_details[envname] = defaultdict(dict)
        env_details[envname]['objects'] = list(frozenset.union(*objectslist))
    except:
        pass
    

pass