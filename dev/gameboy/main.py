import os

import gymnasium as gym
from gymnasium import spaces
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

pyboy = PyBoy(rom_path)
# with open(os.path.join(save_states_path, 'level-1.state'), 'rb') as f:
#     pyboy.load_state(f)
# pyboy.tick(60)
pass
while pyboy.tick():
    pass
# save state 
with open(os.path.join(save_states_path, 'level-1.state'), 'wb') as f:
    pyboy.save_state(f)
pyboy.stop()

# Try this plan:
# Press A and rigth.
# Press A and left.
