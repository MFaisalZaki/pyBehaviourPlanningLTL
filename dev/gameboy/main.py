import os
from pyboy import PyBoy

rom_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'gameboy', 'patched-super-mario.gba')
rom_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'gameboy', 'puzznic.gb')
pyboy = PyBoy(rom_path)

while pyboy.tick():
    pass


pyboy.stop()