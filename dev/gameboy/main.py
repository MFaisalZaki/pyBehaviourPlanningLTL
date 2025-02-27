import os
from pyboy import PyBoy

rom_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'gameboy', 'patched-super-mario.gba')
rom_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'gameboy', 'puzznic.gb')

save_states_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'gameboy', 'puzznic-states')

pyboy = PyBoy(rom_path)

with open(os.path.join(save_states_path, 'level-1.state'), 'rb') as f:
    pyboy.load_state(f)

# load state.

pass



while pyboy.tick():
    pass

# save state 
with open(os.path.join(save_states_path, 'level-1.state'), 'wb') as f:
    pyboy.save_state(f)



pyboy.stop()