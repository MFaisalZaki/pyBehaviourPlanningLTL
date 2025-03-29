
import jax

from planiverse.simulator.simulator import Simulator
from planiverse.problems.retro_games.puzznic import PuzznicGame
from planiverse.problems.real_world_problems.climate_policy.earth_simulation import WorldSimulatorEnv



reward_type='PB'





# env = cG_LAGTPKS_Environment(initial_state_parameters, pars, reward_type)
env = WorldSimulatorEnv()


state, _ = env.reset()

successor_states = env.successors(state)

# ret = env.step(0)




pass





from ext_mcts import mcts, extract_plans, BFS

def done(player, state):
    return state.is_goal()

def generate_successor(action_set, state):
    from copy import deepcopy
    ret_state = deepcopy(state)
    ret_state.apply_action(action_set[0])
    return ret_state

def reward(player, state):
    if state.grid == state.prev_grid: return -1
    if state.is_goal(): return 100
    return 1
    pass

def heuristics(state):
    from planiverse.problems.retro_games.puzznic import Box
    # count how many boxes are left to clear.
    return [len(list(filter(lambda o: isinstance(o, Box), [item for sublist in state.grid for item in sublist])))]

env = PuzznicGame()
env.fix_index(0)
_, _ = env.reset()
env = Simulator(env)

# # simulate this plan.
# plan1 = ['left', 'right-hold', 'left', 'left', 'right-hold', 'right-hold', 'down', 'down', 'down', 'left-hold']
# plan2 = ['left', 'right-hold', 'down', 'down', 'down', 'left-hold', 'left', 'up', 'up', 'up', 'right-hold', 'right-hold']
# plan3 = ['left', 'right-hold', 'left', 'left', 'right-hold', 'right-hold', 'left', 'left', 'down', 'down', 'down', 'right-hold', 'left']

# plan4 = ['left', 'right-hold', 'down', 'down', 'down', 'left-hold', 'right', 'right', 'right-hold', 'left', 'left', 'left', 'up', 'up', 'up',     'right-hold', 'right-hold']
# #       [0,      0,            60.0,   60.0,    60.0,   60.0,        140.0,   140.0,   140.0,        140.0,  140.0,  140.0,  140.0, 140.0, 140.0, 140.0, 200.0, 280.0]
# #       [0,      0,            60.0,   60.0,    60.0,   60.0,        140.0,   140.0,   140.0,        150.0, 150.0, 150.0, 150.0, 150.0, 150.0, 150.0, 210.0, 230.0]

        
# plan5 = ['left', 'right-hold', 'down', 'down', 'down', 'left-hold', 'right', 'right', 'right-hold', 'left', 'left', 'left', 'up', 'up', 'up', 'right-hold', 'right-hold']

# plans = [plan1, plan2, plan3, plan4, plan5]

# for plan in plans:
#     print(env.validate(plan))


for i, s in enumerate(env.simulate(['left', 'right-hold', 'down', 'down', 'down', 'left-hold', 'right', 'right', 'right-hold', 'left', 'left', 'left', 'up', 'up', 'up', 'right-hold', 'right-hold'])):
    print(i)
    print(s)
    print("-------")

# print(env.validate(['left', 'right-hold', 'left', 'left', 'right-hold', 'down', 'down', 'down', 'down', 'right', 'right-hold']))
# print(env.validate(['left', 'right-hold', 'left', 'left', 'right-hold', 'down', 'down', 'down', 'down', 'down', 'left']))

pass



setattr(env, 'num_players', 1)
setattr(env, 'state', env.simulator.state)
setattr(env, 'done', done)
setattr(env, 'action_space_n', env.get_actions())
setattr(env, 'generate_successor', generate_successor)
setattr(env, 'player_ids', range(0,1))
setattr(env, 'reward', reward)
setattr(env, 'heuristics', heuristics)

# root_node = mcts(model=env, iterations=10000, rollout_depth_limit=10)
# TODO: Construct the tree using BFS.

root_node = BFS(env, 1000)
diverse_plans = extract_plans(root_node, k=10, quality=0.0, diversity=0.1)
pass