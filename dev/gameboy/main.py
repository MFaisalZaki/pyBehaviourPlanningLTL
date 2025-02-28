import os

# import gymnasium as gym
# from gymnasium import spaces
import numpy as np
from pyboy import PyBoy

import io

rom_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'gameboy', 'patched-super-mario.gba')
rom_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'gameboy', 'puzznic.gb')

save_states_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'gameboy', 'puzznic-states')
sandbox_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'gameboy', 'sandbox')
os.makedirs(save_states_path, exist_ok=True)



# matrix_shape = (16, 20)


# class GenericPyBoyEnv(gym.Env):

#     def __init__(self, pyboy, debug=False):
#         super().__init__()
#         self.pyboy = pyboy
#         self._fitness=0
#         self._previous_fitness=0
#         self.debug = debug

#         if not self.debug:
#             self.pyboy.set_emulation_speed(0)

#         self.actions = ['','a', 'b', 'left', 'right', 'up', 'down', 'start', 'select']

#         self.action_space = spaces.Discrete(len(self.actions))
#         self.observation_space = spaces.Box(low=0, high=255, shape=matrix_shape, dtype=np.uint8)

#         self.pyboy.game_wrapper.start_game()

#     def step(self, action):
#         assert self.action_space.contains(action), "%r (%s) invalid" % (action, type(action))

#         # Move the agent
#         if action == 0:
#             pass
#         else:
#             self.pyboy.button(self.actions[action])

#         # Consider disabling renderer when not needed to improve speed:
#         # self.pyboy.tick(1, False)
#         self.pyboy.tick(1)

#         done = self.pyboy.game_wrapper.game_over

#         self._calculate_fitness()
#         reward=self._fitness-self._previous_fitness

#         observation=self.pyboy.game_area()
#         info = {}
#         truncated = False

#         return observation, reward, done, truncated, info

#     def _calculate_fitness(self):
#         self._previous_fitness=self._fitness

#         # NOTE: Only some game wrappers will provide a score
#         # If not, you'll have to investigate how to score the game yourself
#         self._fitness=self.pyboy.game_wrapper.score

#     def reset(self, **kwargs):
#         self.pyboy.game_wrapper.reset_game()
#         self._fitness=0
#         self._previous_fitness=0

#         observation=self.pyboy.game_area()
#         info = {}
#         return observation, info

#     def render(self, mode='human'):
#         pass

#     def close(self):
#         self.pyboy.stop()


# puzznic_pyboy = GenericPyBoyEnv(PyBoy(rom_path), False)

# obs, info = puzznic_pyboy.reset()

pass

def construct_state(pyboy):
    state_predicates = set()
    for idx, sprite in enumerate(filter(lambda s: s.on_screen, map(lambda i: pyboy.get_sprite(i), range(0, 40)))):
        state_predicates.add(f'box-at({idx}, {sprite.x}, {sprite.y})')
    return state_predicates


pyboy = PyBoy(rom_path)

# start the game.
pyboy.tick(600)
pyboy.button("start")
pyboy.tick(600)


init_state = construct_state(pyboy)
pass


# while pyboy.tick():
#     pass

# now let's apply an action and keep looping until the action effect is done.

#for now I know that the cursor is at the right place.
# so let's apply this action.



current_state = construct_state(pyboy)
pyboy.button_press('a')
pyboy.button_press('right')
while True:
    state_1 = construct_state(pyboy)
    pyboy.tick(60,False)
    state_2 = construct_state(pyboy)
    if state_1 == state_2:
        break

pyboy.tick(1, True)
pass

# with open(os.path.join(save_states_path, 'level-1.state'), 'wb') as f:
#     pyboy.save_state(f)
# pyboy.stop(False)

# pyboy = PyBoy(rom_path)
# with open(os.path.join(save_states_path, 'level-1.state'), 'rb') as f:
#     pyboy.load_state(f)
# pyboy.tick(60)



pass

# pyboy.button_press('a')

# We need a successor function that receives a state and an action and returns the next state.
# Also, we need to define what are our actions would be. 
# Also, we need to abstract the state representation. I want to have it as FOL predciates.
# 



init_state = construct_state(pyboy)

# actions_to_apply = ['a','right']
actions_to_apply = []#[(pyboy.button_press, 'a'), (pyboy.button_press, 'left')]
cleared_actions  = []
while pyboy.tick():
    if len(actions_to_apply) > 0:
        action = actions_to_apply.pop(0)
        action[0](action[1])
        cleared_actions.append(action[1])
    else:
        for b in cleared_actions:
            pyboy.button_release(b)
    pass



# save state 
with open(os.path.join(save_states_path, 'level-1.state'), 'wb') as f:
    pyboy.save_state(f)
pyboy.stop(False)

pass
# Try this plan:
# Press A and rigth.
# Press A and left.
