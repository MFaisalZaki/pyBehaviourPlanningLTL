
from planiverse.simulator.simulator import Simulator
from planiverse.problems.retro_games.puzznic import PuzznicGame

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

# simulate this plan.
plan = ['left', 'right-hold', 'down', 'down', 'left', 'left', 'down', 'right-hold', 'right', 'up', 'up', 'up', 'left', 'left', 'right-hold', 'right-hold']
for s in env.simulate(plan):
    print(s)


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