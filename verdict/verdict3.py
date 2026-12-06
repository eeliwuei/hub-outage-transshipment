"""Mechanical pre-registered verdict for Round 3 (policy3 + hbound on fresh test3, n=20,000).
Hardened after a pre-verdict audit (DESIGN_MAIN.md entry P3r3c)."""
import os, sys, json, datetime
import numpy as np

MAIN = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(0, os.path.join(MAIN, 'env'))
import core as C
import evaluate as EV

T3_J = os.path.join(MAIN, 'verdict', 'out', 'test3')
T3_A = os.path.join(MAIN, 'verdict', 'out', 'test3_arrays')
sel2b = json.load(open(os.path.join(MAIN, 'baselines2', 'out', 'selection2b.json')))['cells']
bounds2 = json.load(open(os.path.join(MAIN, 'bounds2', 'out', 'bounds2.json')))
hbound = json.load(open(os.path.join(MAIN, 'hbound', 'out', 'hbound.json')))

PRIMARY = ['N10_full', 'N10_hidden', 'N20_full', 'N20_hidden', 'N50_full', 'N50_hidden']
ALL_CELLS = ['N2_full', 'N2_hidden'] + PRIMARY


def load_arr(tag, expect_N=None, expect_obs=None):
    fj = os.path.join(T3_J, tag + '.json')
    assert not os.path.exists(fj + '.started'), f'Stale .started lock for {tag}'
    meta = json.load(open(fj))
    assert meta['split'] == 'test3' and meta['n'] == 20000, f'Bad meta for {tag}: {meta}'
    if expect_N is not None:
        assert meta['N'] == expect_N, f'N mismatch for {tag}'
    if expect_obs is not None:
        assert meta['obs'] == expect_obs, f'obs mismatch for {tag}'
    z = np.load(os.path.join(T3_A, tag + '.npz'))
    d = {k: z[k] for k in z.files}
    assert len(d['reward']) == 20000, f'Length != 20000 for {tag}'
    return d


def load_group(cell, name):
    N = int(cell[1:].split('_')[0])
    obs = cell.split('_')[1]
    if name in ('D1', 'shdpo2', 'shdpo2_probe'):
        rews, wins = [], []
        for s in range(5):
            a = load_arr(f'{cell}_{name}_s{s}', N, obs)
            rews.append(a['reward'])
            wins.append(a['windows'].astype(np.float64))
        return np.mean(rews, axis=0), wins, {'n_seeds': 5, 'seed_means': [float(r.mean()) for r in rews]}
    a = load_arr(f'{cell}_{name}', N, obs)
    return a['reward'], [a['windows'].astype(np.float64)], {'n_seeds': 1}, a


def paired_boot_mean(diff, n_boot=10000, seed=20261203):
    rng = np.random.default_rng(seed)
    n = len(diff)
    obs = float(diff.mean())
    se = float(diff.std(ddof=1) / np.sqrt(n))
    means = np.empty(n_boot)
    bs = 500
    for i in range(0, n_boot, bs):
        k = min(bs, n_boot - i)
        idx = rng.integers(0, n, size=(k, n))
        means[i:i + k] = diff[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    p_one = float((np.sum(means <= 0) + 1) / (n_boot + 1))
    return obs, se, [float(lo), float(hi)], p_one


def fast_cvar(x, alpha=0.95):
    flat = np.ravel(x)
    k = max(1, int(round((1.0 - alpha) * flat.size)))
    return float(np.partition(flat, flat.size - k)[-k:].mean())

def paired_boot_cvar(w_p3, w_ref_list, mu_net, n_boot=2000, seed=20261204):
    rng = np.random.default_rng(seed)
    n = len(w_p3)
    c_p3 = fast_cvar(w_p3) / mu_net
    c_ref = float(np.mean([fast_cvar(w) / mu_net for w in w_ref_list]))
    obs_diff = c_p3 - c_ref
    diffs = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        cp = fast_cvar(w_p3[idx]) / mu_net
        cr = float(np.mean([fast_cvar(w[idx]) / mu_net for w in w_ref_list]))
        diffs[b] = cp - cr
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return dict(cvar_p3=c_p3, cvar_ref=c_ref, diff=obs_diff, lo=float(lo), hi=float(hi), ok=(lo <= 0.0))


def holm(pvals):
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * pvals[idx])
        running = max(running, val)
        adj[idx] = running
    return adj.tolist()


def eval_family(fam_name, ref_map, cells=PRIMARY):
    rows = []
    for c_idx, c in enumerate(cells):
        N = int(c[1:].split('_')[0])
        mu_net = C.net(N).MUTOT
        p3_r, p3_w, _, _ = load_group(c, 'policy3')
        ref_nm = ref_map[c]
        res = load_group(c, ref_nm)
        ref_r, ref_w, ref_meta = res[0], res[1], res[2]
        diff = p3_r - ref_r
        d_mean, d_se, ci95, p_one = paired_boot_mean(diff, seed=20261203 + c_idx)
        gain_pct = 100.0 * d_mean / float(ref_r.mean())
        cv = paired_boot_cvar(p3_w[0], ref_w, mu_net, seed=20262203 + c_idx)
        rows.append(dict(
            cell=c, ref=ref_nm, p3_mean=float(p3_r.mean()), ref_mean=float(ref_r.mean()),
            diff=d_mean, se=d_se, gain_pct=gain_pct, ci95=ci95, p_one=p_one,
            cvar=cv, ref_meta=ref_meta,
        ))
    p_holm = holm([r['p_one'] for r in rows])
    for r, ph in zip(rows, p_holm):
        r['p_holm'] = ph
        r['pass_5pct'] = (r['gain_pct'] >= 5.0) and (ph < 0.05) and (r['ci95'][0] > 0) and r['cvar']['ok']
        r['pass_1pct'] = (r['gain_pct'] >= 1.0) and (ph < 0.05) and (r['ci95'][0] > 0) and r['cvar']['ok']
    return dict(
        family=fam_name,
        n_pass_5pct=sum(1 for r in rows if r['pass_5pct']),
        n_pass_1pct=sum(1 for r in rows if r['pass_1pct']),
        rows=rows,
    )


def main():
    reg_map = {c: sel2b[c]['registered'] for c in PRIMARY}
    regx3_map = {c: sel2b[c]['registered_x3'] for c in PRIMARY}
    strict_2E_map = {c: sel2b[c]['strict_2E'] for c in PRIMARY}
    strict_x3_map = {c: sel2b[c]['strict_x3'] for c in PRIMARY}
    shdpo_map = {c: 'shdpo2' for c in PRIMARY}
    shdpo_probe_map = {c: 'shdpo2_probe' for c in PRIMARY if 'hidden' in c}

    fams = {
        'registered': eval_family('registered', reg_map, PRIMARY),
        'registered_x3': eval_family('registered_x3', regx3_map, PRIMARY),
        'strict_2E': eval_family('strict_2E', strict_2E_map, PRIMARY),
        'strict_x3': eval_family('strict_x3', strict_x3_map, PRIMARY),
        'vs_shdpo2': eval_family('vs_shdpo2', shdpo_map, PRIMARY),
        'vs_shdpo2_probe': eval_family('vs_shdpo2_probe', shdpo_probe_map, [c for c in PRIMARY if 'hidden' in c]),
    }

    # (b) Bounds check + Minor-1 cross-check against bounds2.json
    b_rows = {}
    for c in ALL_CELLS:
        N = int(c[1:].split('_')[0])
        obs = c.split('_')[1]
        p3_r, _, _, _ = load_group(c, 'policy3')
        m = float(p3_r.mean())
        se = float(p3_r.std(ddof=1) / np.sqrt(len(p3_r)))
        hc = hbound['cells'][f'N{N}_k0.0']
        ub_full = hc['full_info_exact'] if N == 2 else hc['full_info_ub']
        if N >= 10:
            b2_ub = bounds2['ir2'][f'N{N}_k0.0']['ub95']
            assert abs(ub_full - b2_ub) < 1e-6, f'bounds2 vs hbound mismatch at N{N}: {ub_full} vs {b2_ub}'
        ub_hid = hc['hidden_ub']
        ub_hid_src = hc['hidden_ub_from']
        gap_full = 100.0 * (1.0 - m / ub_full)
        gap_hid = 100.0 * (1.0 - m / ub_hid) if obs == 'hidden' else None
        gap_eff = gap_full if obs == 'full' else gap_hid
        b_rows[c] = dict(
            p3_mean=m, p3_se=se, ub_full=ub_full, ub_hid=ub_hid if obs == 'hidden' else None,
            ub_hid_src=ub_hid_src if obs == 'hidden' else None,
            gap_full_pct=gap_full, gap_hid_pct=gap_hid, gap_effective_pct=gap_eff,
            pass_5pct_with_hbound=(gap_eff <= 5.0),
            pass_5pct_full_only=(gap_full <= 5.0),
        )

    b_pass_hbound = sum(1 for c in PRIMARY if b_rows[c]['pass_5pct_with_hbound'])
    b_pass_fullonly = sum(1 for c in PRIMARY if b_rows[c]['pass_5pct_full_only'])

    # M6: Descriptive headroom table vs strict_2E
    headroom_rows = []
    for r in fams['strict_2E']['rows']:
        c = r['cell']
        ub = b_rows[c]['ub_full'] if 'full' in c else b_rows[c]['ub_hid']
        max_gain_pct = 100.0 * (ub / r['ref_mean'] - 1.0)
        closed_pct = 100.0 * r['diff'] / (ub - r['ref_mean']) if ub > r['ref_mean'] else 0.0
        headroom_rows.append(dict(cell=c, ref=r['ref'], ref_mean=r['ref_mean'], ub=ub,
                                  max_possible_gain_pct=max_gain_pct, actual_gain_pct=r['gain_pct'],
                                  headroom_closed_pct=closed_pct))

    # M1/F2: Descriptive component ablations with strict assertions
    abl_rows = []
    for c in PRIMARY:
        p3_r, _, _, p3_raw = load_group(c, 'policy3')
        kinds = ['P3_raw_ir2', 'P3_no_trans'] + (['P3_no_probe'] if 'hidden' in c else [])
        for k in kinds:
            ar, _, _, a_raw = load_group(c, k)
            assert not np.array_equal(ar, p3_r), f'M1 FAIL: {c} {k} identical to policy3!'
            if k == 'P3_no_trans' and 'trans' in a_raw:
                assert float(np.max(np.abs(a_raw['trans']))) == 0.0, f'M1 FAIL: {c} P3_no_trans has nonzero trans!'
            diff = p3_r - ar
            d_mean, d_se, ci95, _ = paired_boot_mean(diff, n_boot=4000)
            loss_pct = 100.0 * d_mean / float(p3_r.mean())
            abl_rows.append(dict(
                cell=c, ablation=k, p3_mean=float(p3_r.mean()), abl_mean=float(ar.mean()),
                loss=d_mean, se=d_se, loss_pct=loss_pct, ci95=ci95,
            ))

    # M7: 2x2 probe decomposition on hidden cells
    probe_2x2 = []
    for c in ['N10_hidden', 'N20_hidden', 'N50_hidden']:
        p3_r, _, _, _ = load_group(c, 'policy3')
        p3_np, _, _, _ = load_group(c, 'P3_no_probe')
        sh_r, _, _ = load_group(c, 'shdpo2')
        sh_p, _, _ = load_group(c, 'shdpo2_probe')
        d_probe_p3, se1, ci1, _ = paired_boot_mean(p3_r - p3_np, n_boot=4000)
        d_probe_sh, se2, ci2, _ = paired_boot_mean(sh_p - sh_r, n_boot=4000)
        d_inter, se3, ci3, _ = paired_boot_mean((p3_r - p3_np) - (sh_p - sh_r), n_boot=4000)
        d_p3_vs_shp, se4, ci4, _ = paired_boot_mean(p3_r - sh_p, n_boot=4000)
        probe_2x2.append(dict(
            cell=c, p3=float(p3_r.mean()), p3_no_probe=float(p3_np.mean()),
            shdpo2=float(sh_r.mean()), shdpo2_probe=float(sh_p.mean()),
            probe_effect_on_p3=dict(diff=d_probe_p3, se=se1, ci95=ci1),
            probe_effect_on_shdpo2=dict(diff=d_probe_sh, se=se2, ci95=ci2),
            interaction=dict(diff=d_inter, se=se3, ci95=ci3),
            p3_minus_shdpo2_probe=dict(diff=d_p3_vs_shp, se=se4, ci95=ci4, pct=100.0 * d_p3_vs_shp / float(sh_p.mean())),
        ))

    # (d) N=2 vs every Kim method (M11: dynamic argmax and d_met)
    kim_rows = {}
    for k in ('K1-greedy', 'K1-sampled', 'K2-greedy', 'K2-sampled', 'K3-greedy', 'K3-sampled'):
        smeans = [float(load_arr(f'N2_full_{k}_s{s}', 2, 'full')['reward'].mean()) for s in range(5)]
        kim_rows[k] = dict(mean=float(np.mean(smeans)), seeds=smeans)
    kim_best_name = max(kim_rows, key=lambda k: kim_rows[k]['mean'])
    kim_best = kim_rows[kim_best_name]['mean']
    n2_f = b_rows['N2_full']['p3_mean']
    n2_h = b_rows['N2_hidden']['p3_mean']
    d_met = (n2_f >= 1.2 * kim_best) and (n2_h >= 1.2 * kim_best)

    # F1 & M2: Honest mechanical verdicts (NO hybrid breakthrough label!)
    a_reg_5 = fams['registered']['n_pass_5pct'] >= 4
    a_strict_5 = fams['strict_2E']['n_pass_5pct'] >= 4
    a_strict_1 = fams['strict_2E']['n_pass_1pct'] >= 4
    b_met_hbound = b_pass_hbound >= 4
    b_met_fullonly = b_pass_fullonly >= 4
    c_prereg_tested = False  # F2: P3_no_trans/raw_ir2/no_probe are component ablations, not A1/A4

    def classify(b_ok):
        if a_reg_5 and a_strict_5 and b_ok and c_prereg_tested and d_met:
            return 'breakthrough'
        if a_strict_1 and b_ok and d_met:
            return 'useful_not_breakthrough'
        return 'no_breakthrough'

    verdict_hbound = classify(b_met_hbound)
    verdict_fullonly = classify(b_met_fullonly)

    out = dict(
        round=3,
        timestamp=datetime.datetime.utcnow().isoformat() + 'Z',
        split='test3',
        n_episodes=20000,
        verdict_with_hbound=verdict_hbound,
        verdict_full_bound_only=verdict_fullonly,
        criteria=dict(
            a_registered=dict(pass_5pct=fams['registered']['n_pass_5pct'], pass_1pct=fams['registered']['n_pass_1pct'], required=4, met=a_reg_5),
            a_strict_2E=dict(pass_5pct=fams['strict_2E']['n_pass_5pct'], pass_1pct=fams['strict_2E']['n_pass_1pct'], required=4, met_5pct=a_strict_5, met_1pct=a_strict_1),
            a_strict_x3=dict(pass_5pct=fams['strict_x3']['n_pass_5pct'], pass_1pct=fams['strict_x3']['n_pass_1pct'], required=4),
            b_gap_le_5pct=dict(pass_with_hbound=b_pass_hbound, pass_full_bound_only=b_pass_fullonly, required=4, met_with_hbound=b_met_hbound, met_full_bound_only=b_met_fullonly),
            c_structure=dict(preregistered_A1_A4_tested=False, note='Descriptive component ablations (raw_ir2, no_trans, no_probe) reported separately per P3r3c.'),
            d_kim_n2=dict(kim_best_name=kim_best_name, kim_best=kim_best, n2_full=n2_f, n2_hidden=n2_h, ratio_full=n2_f / kim_best, ratio_hidden=n2_h / kim_best, met=d_met),
        ),
        families=fams,
        bounds=b_rows,
        headroom=headroom_rows,
        ablations_descriptive=abl_rows,
        probe_2x2=probe_2x2,
        kim=kim_rows,
    )

    md = [
        '# Round 3 Formal Verdict (`policy3` + `hbound`, fresh `test3`, n = 20,000, post-audit)',
        '',
        f"- **Verdict (with R3/HB1 hidden certificate for (b))**: **`{verdict_hbound}`**",
        f"- **Verdict (original full-info bound only for (b))**: **`{verdict_fullonly}`**",
        '',
        '## Criteria Summary',
        f"- **(a) Registered (B1-B5, >=5%, Holm, no detected increase in CVaR95)**: **{fams['registered']['n_pass_5pct']}/6** (note: full-obs B5 is untuned, 0 train episodes).",
        f"- **(a-strict) Strict reference (B1-B6, B6-belief, anchor, D1)**: **{fams['strict_2E']['n_pass_5pct']}/6** at >=5% (strict_x3: {fams['strict_x3']['n_pass_5pct']}/6); **{fams['strict_2E']['n_pass_1pct']}/6** at >=1%.",
        f"- **(b) Gap <= 5% to numerically certified upper bound**: **{b_pass_hbound}/6** with R3/HB1 hidden certificate; **{b_pass_fullonly}/6** with full-info bound only.",
        '- **(c) Structure matters (A1/A4)**: **Not directly tested in pre-registered A1/A4 form** (descriptive component ablations reported separately).',
        f"- **(d) N=2 beats every Kim method by >=20%**: **{'PASS' if d_met else 'FAIL'}** (best Kim {kim_best_name} = {kim_best:.1f} vs policy3 N2_full {n2_f:.1f} [{n2_f/kim_best:.2f}x], N2_hidden {n2_h:.1f} [{n2_h/kim_best:.2f}x]).",
        '',
    ]
    for fk in ('registered', 'strict_2E', 'strict_x3', 'vs_shdpo2', 'vs_shdpo2_probe'):
        f = fams[fk]
        md.append(f"## Family: {fk} ({f['n_pass_5pct']}/{len(f['rows'])} >=5%, {f['n_pass_1pct']}/{len(f['rows'])} >=1%)")
        md.append('| cell | ref | policy3 | ref test3 | diff (SE) | gain % | 95% CI | p Holm | CVaR diff [CI] | pass 5% |')
        md.append('|---|---|---|---|---|---|---|---|---|---|')
        for r in f['rows']:
            cv = r['cvar']
            md.append(f"| {r['cell']} | {r['ref']} | {r['p3_mean']:.1f} | {r['ref_mean']:.1f} | {r['diff']:+.1f} ({r['se']:.2f}) | {r['gain_pct']:+.2f}% | [{r['ci95'][0]:.1f}, {r['ci95'][1]:.1f}] | {r['p_holm']:.4f} | {cv['diff']:+.3f} [{cv['lo']:+.3f}, {cv['hi']:+.3f}] | {'yes' if r['pass_5pct'] else 'no'} |")
        md.append('')

    md.append('## (b) Numerically Certified Upper Bounds (`bounds2` full / `hbound` hidden)')
    md.append('| cell | policy3 (SE) | full-info UB | gap vs full | hidden UB (method) | gap vs hidden | <=5% (hbound) |')
    md.append('|---|---|---|---|---|---|---|')
    for c in ALL_CELLS:
        r = b_rows[c]
        hb_s = f"{r['ub_hid']:.1f} ({r['ub_hid_src']})" if r['ub_hid'] is not None else '-'
        gh_s = f"{r['gap_hid_pct']:.2f}%" if r['gap_hid_pct'] is not None else '-'
        md.append(f"| {c} | {r['p3_mean']:.1f} ({r['p3_se']:.2f}) | {r['ub_full']:.1f} | {r['gap_full_pct']:.2f}% | {hb_s} | {gh_s} | {'yes' if r['pass_5pct_with_hbound'] else 'no'} |")
    md.append('')

    md.append('## Descriptive Headroom Analysis vs Strict Reference (M6)')
    md.append('| cell | strict ref | ref test3 | matched UB | max possible gain | actual gain | headroom closed |')
    md.append('|---|---|---|---|---|---|---|')
    for h in headroom_rows:
        md.append(f"| {h['cell']} | {h['ref']} | {h['ref_mean']:.1f} | {h['ub']:.1f} | {h['max_possible_gain_pct']:.2f}% | +{h['actual_gain_pct']:.2f}% | {h['headroom_closed_pct']:.1f}% |")
    md.append('')

    md.append('## 2x2 Probe Attribution Decomposition on Hidden Cells (M7)')
    md.append('| cell | D2P | D2P no-probe | S-HDPO v2 | S-HDPO v2 + probe | probe on D2P | probe on S-HDPO | D2P vs S-HDPO+probe |')
    md.append('|---|---|---|---|---|---|---|---|')
    for p in probe_2x2:
        md.append(f"| {p['cell']} | {p['p3']:.1f} | {p['p3_no_probe']:.1f} | {p['shdpo2']:.1f} | {p['shdpo2_probe']:.1f} | {p['probe_effect_on_p3']['diff']:+.1f} | {p['probe_effect_on_shdpo2']['diff']:+.1f} | {p['p3_minus_shdpo2_probe']['diff']:+.1f} ({p['p3_minus_shdpo2_probe']['pct']:+.2f}%) |")
    md.append('')

    md.append('## Descriptive Component Ablations on `test3` (F2/M1)')
    md.append('| cell | ablation | policy3 | ablation mean | loss (SE) | loss % |')
    md.append('|---|---|---|---|---|---|')
    for r in abl_rows:
        md.append(f"| {r['cell']} | {r['ablation']} | {r['p3_mean']:.1f} | {r['abl_mean']:.1f} | {r['loss']:+.1f} ({r['se']:.2f}) | {r['loss_pct']:.2f}% |")

    output_dir = os.path.join(MAIN, 'verdict', 'out')
    json_text = json.dumps(out, indent=2, default=serialize_numpy, allow_nan=False)
    atomic_write(os.path.join(output_dir, 'verdict3_tables.md'), '\n'.join(md) + '\n')
    atomic_write(os.path.join(output_dir, 'verdict3.json'), json_text + '\n')
    print('WROTE verdict3.json & verdict3_tables.md -> with_hbound:', verdict_hbound, '| full_only:', verdict_fullonly)



def serialize_numpy(value):
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f'Unsupported result type: {type(value).__name__}')


def atomic_write(path, content):
    from tempfile import NamedTemporaryFile

    with NamedTemporaryFile(mode='w', encoding='utf-8', dir=os.path.dirname(path),
                            prefix='.verdict3-', delete=False) as output:
        temp_path = output.name
        try:
            output.write(content)
            output.flush()
            os.fsync(output.fileno())
            output.close()
            os.replace(temp_path, path)
        finally:
            if os.path.exists(temp_path):
                os.unlink(temp_path)


if __name__ == '__main__':
    main()
