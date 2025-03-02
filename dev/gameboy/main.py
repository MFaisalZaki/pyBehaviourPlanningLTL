import os

# import gymnasium as gym
# from gymnasium import spaces
import numpy as np
from pyboy import PyBoy

import io
from enum import Enum

class Actions(Enum):
    IDLE = 0
    LEFT_MOVE_PRESS = 1
    RIGHT_MOVE_PRESS = 2
    UP_MOVE_PRESS = 3
    DOWN_MOVE_PRESS = 4
    LEFT_HOLD_PRESS = 5
    RIGHT_HOLD_PRESS = 6
    UP_HOLD_PRESS = 7
    DOWN_HOLD_PRESS = 8
    RELEASE = 9

rom_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'gameboy', 'patched-super-mario.gba')
rom_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'gameboy', 'puzznic.gb')

save_states_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'gameboy', 'puzznic-states')
sandbox_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'gameboy', 'sandbox')
os.makedirs(save_states_path, exist_ok=True)


pass

def get_successor_state(pyboy, current_state, actionslist):
    pass

def construct_state(pyboy):
    state_predicates = set()
    for idx, sprite in enumerate(filter(lambda s: s.on_screen, map(lambda i: pyboy.get_sprite(i), range(0, 40)))):
        state_predicates.add(f'box-at({idx}, {sprite.x}, {sprite.y})')
    return state_predicates

def apply_actions(pyboy, actionslist):
    # TODO: We need to save the state before applying the actions.
    for action, actionmode_fn in actionslist:
        actionmode_fn(action)
    while True:
        state_1 = construct_state(pyboy)
        pyboy.tick(60,False)
        state_2 = construct_state(pyboy)
        if state_1 == state_2:
            break
    pyboy.tick(1, True)
    return construct_state(pyboy)


pyboy = PyBoy(rom_path, sound_volume=0)

while pyboy.tick():
    if pyboy.memory[0xC048:0xC04B] == [88, 48, 172]: # wait for the start menu
        pyboy.button("start")
    if pyboy.memory[0xC000] != 0: # wait for the level to start.
        break

# Save this state.
current_state = io.BytesIO()
current_state.seek(0)
pyboy.save_state(current_state)
pyboy.tick(60, True)
pass
# Apply the actions.
apply_actions(pyboy, [('a', pyboy.button_press), ('right', pyboy.button_press)])
# Copy the new state.
new_state = io.BytesIO()
new_state.seek(0)
pyboy.save_state(new_state)
pyboy.tick(60, True)
pass
# restore the original state.
current_state.seek(0)
pyboy.load_state(current_state)
pyboy.tick(60, True)
pass

while pyboy.tick():
    pass

# ('0xc8f9', '0xc0')
# ('0xc8fa', '0x82')
# ('0xcaef', '0x92')

# 4C 60 24 10 4C 68 26 10 1C 14 44 00 1C 1C 46 00 2C 14 48
# 4C 6C 24 10 4C 74 26 10 1C 14 44 00 1C 1C 46 00 2C 14 48
# 4C 60 24 10 4C 68 26 10 1C 14 44 00 1C 1C 46 00 2C 14 48
# 4C 60 24 10 4C 68 26 10 1C 14 44 00 1C 1C 46 00 00 14 48
# 70 6C 24 10 70 74 26 10 1C 14 44 00 1C 1C 46 00 00 14 48


# 70 60 24 10 70 68 26 10 1C 14 2C 00 1C 1C 2E 00 2C 14 48

# 4C 60 24 10 4C 68 26 10 1C 14 2C 00 1C 1C 2E 00 2C 14 30
# 70 6C 24 10 70 74 26 10 1C 14 30 00 1C 1C 32 00 00 14 30

# 64 84 24 10 64 8C 26 10 1C 14 40 00 1C 1C 42 00 2C 14 44

# 88 60 24 10 88 68 26 10 1C 14 40 00 1C 1C 42 00 2C 14 44
# 70 6C 24 10 70 74 26 10 1C 14 40 00 1C 1C 42 00 2C 14 44

pass

# [36, 38, 68, 70, 72, 74, 172]
# [36, 38, 68, 70, 72, 74, 172]


# # start the game.
# pyboy.tick(600, False)
# 
# pyboy.tick(600, True)


pass

while pyboy.tick():
    print(pyboy.memory[0xFE48])

addr_value = [(hex(addr).upper(), pyboy.memory[addr]) for addr in range(0xC000, 0xDFF1)]

    







# new_state = apply_actions(pyboy, [('a', pyboy.button_press), ('right', pyboy.button_press)])

init_state = construct_state(pyboy)
pass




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
