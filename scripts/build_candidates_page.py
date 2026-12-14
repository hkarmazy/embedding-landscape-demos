"""Comparison page for learner x graph, on the same 20 test seeds (100-119), every token named:
  A  today's learner (full), original graph      runs_sparse/main (full)            [Study A, frozen]
  B  today's learner (full), shuffled graph      runs_sparse/graph_shuffle (shuffled_graph)
  C  logit_adjust, original graph                runs_sparse/main (logit_adjust)    [Study A, frozen]
  D  logit_adjust, shuffled graph                runs_sparse/logit_shuffle (sg_logit_adjust)
Accuracy from summary.csv; space measures from results.json (test_isolated); the 3D view is
the image-alone embedding (emb) of seed 100's Zipf-SW run, every test image, projected to its
own first three principal directions. Writes results/candidates_comparison.html.
Usage (from the project folder): .venv/bin/python results/scripts/build_candidates_page.py
"""
import csv, json, os, sys
import numpy as np
from scipy import stats

ROOT = os.getcwd()
sys.path.insert(0, os.path.join(ROOT, 'results', 'scripts')); sys.path.insert(0, ROOT)
import landscape_analysis as LA   # noqa: E402  (embed_test_images)
import yaml

SETS = {'A': dict(folder='runs_sparse/main', variant='full', tables='results/study_A_step7/tables/base_tables.txt',
                  label="Today's learner, original graph", short='full · original graph'),
        'B': dict(folder='runs_sparse/graph_shuffle', variant='shuffled_graph',
                  tables='results/graph_shuffle_control/graphshuffle_tables.txt',
                  label="Today's learner, shuffled graph", short='full · shuffled graph'),
        'C': dict(folder='runs_sparse/main', variant='logit_adjust', tables='results/study_A_step7/tables/base_tables.txt',
                  label='logit_adjust, original graph', short='logit_adjust · original graph'),
        'D': dict(folder='runs_sparse/logit_shuffle', variant='sg_logit_adjust',
                  tables='results/logit_shuffle/tables/logitshuffle_tables.txt',
                  label='logit_adjust, shuffled graph', short='logit_adjust · shuffled graph')}
MEAS = [('zipfsw_rare_macro', 'Rare', 'in context'), ('zipfsw_frequent_macro', 'Frequent', 'in context'),
        ('isolated_rare', 'Rare', 'alone'), ('isolated_frequent', 'Frequent', 'alone'),
        ('uniform_rare', 'Rare', 'random order'), ('uniform_frequent', 'Frequent', 'random order')]
pct = lambda v: float(v) * 100 if abs(float(v)) <= 1 else float(v)


def ci(xs):
    xs = np.asarray(xs, float); m = xs.mean()
    h = stats.t.ppf(0.975, len(xs) - 1) * xs.std(ddof=1) / np.sqrt(len(xs))
    return round(float(m), 2), round(float(m - h), 2), round(float(m + h), 2), len(xs)


data = {'sets': {}, 'meas': [{'key': k, 'group': g, 'test': t} for k, g, t in MEAS]}
cfg = yaml.safe_load(open(os.path.join(ROOT, 'config_sparse.yaml')))
for key, s in SETS.items():
    rows = [r for r in csv.DictReader(open(os.path.join(s['folder'], 'summary.csv')))
            if r['variant'] == s['variant'] and float(r['naming_rate']) == 1.0]
    entry = {'label': s['label'], 'short': s['short'], 'source': f"{s['folder']}/summary.csv ({s['variant']})",
             'acc': {}, 'space': {}, 'n': {}}
    for cond in ('uniform', 'zipf_sw'):
        rs = [r for r in rows if r['condition'] == cond]
        entry['n'][cond] = len(rs)
        entry['acc'][cond] = {k: ci([pct(r[k]) for r in rs]) for k, _, _ in MEAS}
        gain = [pct(r['context_gain_rare']) for r in rs]
        entry['acc'][cond]['context_gain_rare'] = ci(gain)
        sp = {}
        for space in ('representation', 'representation_output'):
            vals = {m: [] for m in ('total_var', 'separation', 'eff_dim', 'spread_frequent', 'spread_rare')}
            for r in rs:
                d = json.load(open(os.path.join(s['folder'], r['run_name'], 'results.json')))['test_isolated'][space]
                for m in vals:
                    vals[m].append(d[m])
            sp[space] = {m: (ci(v) if m != 'total_var' else
                             [round(float(np.exp(np.mean(np.log(v)))), 4)]) for m, v in vals.items()}
        entry['space'][cond] = sp
    # 3D: emb of every test image, Zipf-SW run of seed 100
    run_dir = os.path.join(s['folder'], f"zipf_sw_r100_{s['variant']}_s100")
    emb = LA.embed_test_images(run_dir, cfg).astype(float)            # [32, 100, 64]
    X = emb.reshape(-1, emb.shape[-1]); c = X.mean(0)
    U, S, Vt = np.linalg.svd(X - c, full_matrices=False)
    P = (X - c) @ Vt[:3].T
    P /= np.abs(P).max()
    cent = np.stack([P[k * 100:(k + 1) * 100].mean(0) for k in range(32)])
    entry['cloud'] = {'pts': np.round(P, 3).tolist(), 'centres': np.round(cent, 3).tolist(),
                      'var3': round(float((S[:3] ** 2).sum() / (S ** 2).sum()), 3), 'run': run_dir}
    data['sets'][key] = entry

for key, s in SETS.items():
    flag_line = open(os.path.join(ROOT, s['tables'])).readline()
    flagged = {x.strip() for x in flag_line.split('->', 1)[1].split(',')} if '->' in flag_line else set()
    mine = sorted(f for f in flagged if f'_{s["variant"]}_' in f)
    rs = [r for r in csv.DictReader(open(os.path.join(s['folder'], 'summary.csv')))
          if r['variant'] == s['variant'] and r['condition'] == 'zipf_sw' and r['run_name'] not in flagged]
    data['sets'][key]['flagged'] = mine
    data['sets'][key]['rare_ctx_without_flagged'] = [round(float(np.mean([pct(r['zipfsw_rare_macro']) for r in rs])), 1), len(rs)]
tpl = open(os.path.join(ROOT, 'results', 'scripts', 'candidates_template.html')).read()
out = os.path.join(ROOT, 'results', 'candidates_comparison.html')
open(out, 'w').write(tpl.replace('/*DATA*/null', json.dumps(data, separators=(',', ':'))))
print('wrote', out, f'{os.path.getsize(out) / 1e6:.2f} MB')
for k, e in data['sets'].items():
    print(k, e['label'], 'n', e['n'], 'zipf_sw rare in ctx', e['acc']['zipf_sw']['zipfsw_rare_macro'],
          'alone', e['acc']['zipf_sw']['isolated_rare'], '3D var', e['cloud']['var3'])
