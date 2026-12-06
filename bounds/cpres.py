"""Keep a copy of a finished run's outputs under a *_surrogate name: python cpres.py N KFRAC"""
import shutil, sys, os
N, kf = sys.argv[1], sys.argv[2]; o = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out')
for ext in ('.json', '.log', '_tables.npz'):
    shutil.copy(os.path.join(o, f'lagr_N{N}_k{kf}{ext}'), os.path.join(o, f'lagr_N{N}_k{kf}_surrogate{ext}'))
