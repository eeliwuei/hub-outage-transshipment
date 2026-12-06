"""bounds2/extras.py -- N = 3 validation, coarse-lattice DP and path accounting; called by collect2.py."""
import os, re, json, glob
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, 'out')


def coarse():
    o = {}
    for f in sorted(glob.glob(os.path.join(OUT, 'dpc_N*_k0.0_DL*_cap400_s100.json'))):
        d = json.load(open(f)); o[f"N{d['N']}_DL{d['DL']}"] = {k: d[k] for k in ('gain_mid', 'lo', 'hi', 'lattice', 'cap', 'smax', 'tol', 'iters', 'finished', 'wall_s')}
    o['sensitivity_checks'] = {os.path.basename(f)[:-5]: json.load(open(f))['gain_mid'] for f in sorted(glob.glob(os.path.join(OUT, 'dpc_N*chk.json')))}
    return o


def n3(pool):
    fs = sorted(glob.glob(os.path.join(OUT, 'ir2_val_N3_k0.0_*_f[12].json')))
    if not fs: return dict(finished=False, note='no val run')
    c = pool(fs)
    lg = os.path.join(OUT, 'lagr_N3_k0.0.json')
    if os.path.exists(lg):
        d = json.load(open(lg)); c['lagrangian_UB'] = max(d['UB'], d['UB_big_grid']); c['lagrangian_note'] = 'max of the 1x and 1.5x grid; no larger ladder was run'
    return c


def paths():
    """Exogenous paths generated (headers of every log of this folder; re-used paths counted each time)."""
    tot = {}; per = {}; n_logs = 0
    for f in glob.glob(os.path.join(OUT, '**', '*.log'), recursive=True):
        h = open(f).readline()
        m = {k: re.search(r"'%s': '?([\w.]+)'?" % k, h) for k in ('np', 'T', 'burn', 'split', 'mode')}
        if not (m['np'] and m['T']): continue
        n_logs += 1
        mode = m['mode'].group(1) if m['mode'] else 'eval'
        sp = 'train' if mode == 'train' else (m['split'].group(1) if m['split'] else '?')
        burn = int(m['burn'].group(1)) if m['burn'] else 1500
        n = int(m['np'].group(1)); T = int(m['T'].group(1))
        a = per.setdefault(sp, [0, 0]); a[0] += n; a[1] += n * (T + burn)
    v = per.setdefault("val", [0, 0]); v[0] += 8; v[1] += 8 * (1040 + 1500)      # overwritten log, see note
    return dict(n_logs=n_logs, by_split={k: dict(paths=v[0], periods=v[1]) for k, v in per.items()},
                note='planned paths from log headers (an aborted run is counted at its planned size); checks (3 paths), the jointdp2 '
                     'diagnostic (32 dev paths) and the timing of dp runs are not included; the first N=50 kfrac 0.5 val attempt (8 paths) had its log overwritten by the restart and is added: +8 val paths. The killed first N=3 V_b training (64 train paths, log overwritten) and domcheck.py (dev: 16 + 16 paths at N=2 plus one killed repeat, 8 at N=10; 4-5 simple policies per path) are NOT in these counts')
