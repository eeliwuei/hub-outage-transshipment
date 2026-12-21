"""Base init tables for make_env.py (run in the master tree, base environment). usage: python build_base_init.py N"""
import os, sys
HERE0 = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE0, '..', 'policy3'))
from planner3 import *
N = int(sys.argv[1]); z = np.load(os.path.join(OUT, f'cma_N{N}_hidden_c.npz')); kit = Kit(N, bool(z['lump'])); ex = kit.ex
np.savez_compressed(os.path.join(HERE0, f'base_init_N{N}.npz'), sl=z['sl'], r=np.asarray(ex.r), m=np.asarray(ex.m), zown=kit.zown, G=kit.G, s=kit.s)
print(N, z['sl'].shape, kit.G, kit.s.round(3).tolist())
