"""Training-landscape demo: how the image space changes during training (settings seed 0).

Reads runs_sparse/snapshot_demo/<condition>_r100_sg_logit_adjust_snap_s0/: snapshots.npz (emb of
every test image, freq_hat, at the snapshot epochs) and metrics.csv (accuracy per epoch).
For each condition, the plane is the first two principal directions of the trained (last)
snapshot, fixed for all epochs. Both conditions share one scale: the frame is set by the
largest extent reached by either run at any epoch, so sizes can be compared across panels and
epochs. At each epoch every object is a valley in that plane: centre =
mean of its projected test images, width = their spread, weight = the learner's freq_hat.
Height = -log of the weighted sum of valleys (a 2-D drawing of the landscape; measures in
64 dimensions are in the landscape analysis). Writes results/training_landscape.html.
"""
import csv, json, os
import numpy as np

ROOT = os.getcwd()
FOLDER = os.path.join(ROOT, 'runs_sparse', 'snapshot_demo')
CONDS = [('uniform', 'Uniform training'), ('zipf_sw', 'Zipf + small-world training')]
G, PER_OBJ, CAP = 64, 25, 9.0
data = {'conds': {}, 'grid': G}
loaded = {}
for cond, label in CONDS:
    run = os.path.join(FOLDER, f'{cond}_r100_sg_logit_adjust_snap_s0')
    snap = np.load(os.path.join(run, 'snapshots.npz'))
    emb = snap['emb'].astype(np.float64)
    last = emb[-1].reshape(-1, emb.shape[-1])
    centre = last.mean(0)
    _, _, Vt = np.linalg.svd(last - centre, full_matrices=False)
    loaded[cond] = (run, snap, emb, (emb - centre) @ Vt[:2].T)     # projections [S, C, N, 2]
half = 1.1 * max(np.abs(v[3]).max() for v in loaded.values())     # one frame for both runs and all epochs
data['frame_units'] = round(float(half), 2)
for cond, label in CONDS:
    run, snap, emb, proj = loaded[cond]
    epochs, freq = snap['epochs'].tolist(), snap['freq_hat'].astype(np.float64)
    S, C, N, D = emb.shape
    total_var = [round(float(emb[i].reshape(-1, D).var(0).sum()), 1) for i in range(S)]
    proj = proj / half
    xs = np.linspace(-1, 1, G)
    XX, YY = np.meshgrid(xs, xs)
    pts = np.stack([XX.ravel(), YY.ravel()], 1)
    acc = {}
    for r in csv.DictReader(open(os.path.join(run, 'metrics.csv'))):
        acc[int(r['epoch'])] = (float(r['val_acc_rare']) * 100, float(r['alone_acc_rare']) * 100)
    frames = []
    for s in range(S):
        mu = proj[s].mean(1)                                       # [C, 2]
        var = ((proj[s] - mu[:, None]) ** 2).sum(-1).mean(1) / 2 + 1e-4
        w = np.clip(freq[s], 1e-6, None); w = w / w.sum()
        d2 = ((pts[:, None, :] - mu[None]) ** 2).sum(-1)
        logp = np.log(w)[None] - np.log(2 * np.pi * var)[None] - d2 / (2 * var[None])
        m = logp.max(1, keepdims=True)
        E = -(m[:, 0] + np.log(np.exp(logp - m).sum(1)))
        depth = np.clip(E.min() + CAP - E, 0, CAP) / CAP           # 1 = deepest point, 0 = plateau
        owner = logp.argmax(1)
        keep = np.concatenate([np.arange(k * N, k * N + PER_OBJ) for k in range(C)])
        dots = proj[s].reshape(-1, 2)[keep]
        e = epochs[s]
        frames.append({'epoch': e, 'total_var': total_var[s], 'depth': np.round(depth, 3).tolist(), 'owner_frequent': (owner < 9).astype(int).tolist(),
                       'dots': np.round(dots, 3).tolist(), 'centres': np.round(mu, 3).tolist(),
                       'acc_ctx': round(acc[e][0], 1) if e in acc else None, 'acc_alone': round(acc[e][1], 1) if e in acc else None})
    data['conds'][cond] = {'label': label, 'frames': frames, 'run': os.path.relpath(run, ROOT), 'per_obj': PER_OBJ}
    print(cond, 'epochs', epochs, 'final rare in context', frames[-1]['acc_ctx'], 'alone', frames[-1]['acc_alone'])
tpl = open(os.path.join(ROOT, 'results', 'scripts', 'training_landscape_template.html')).read()
out = os.path.join(ROOT, 'results', 'training_landscape.html')
open(out, 'w').write(tpl.replace('/*DATA*/null', json.dumps(data, separators=(',', ':'))))
print('wrote', out, f'{os.path.getsize(out) / 1e6:.2f} MB')
