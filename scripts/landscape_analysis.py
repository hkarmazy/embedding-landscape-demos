"""Exploratory analysis (not one of the planned analyses): does the trained learner hold a
landscape of lakes, ponds and channels in its image space?

For each run, from its own files only:
  valleys   one per object: centre = the learner's prototype (learned_stats.npz centroids),
            width = the spread of that object's 100 test images in emb (the image alone),
            weight = the learner's frequency estimate (freq_hat). No depth is added.
  energy    E(z) = -log sum_k freq_k N(z; centre_k, width_k^2 I), in all 64 dimensions.
Measures
  M1 depth   the climb out of a valley along the lowest straight path to another valley;
             rank correlation with frequency, and the same with every width set equal.
  M2 ridges  ridge height between two valleys, (max E on the segment - E at the two ends,
             averaged); objects linked in the run's small-world graph against unlinked.
             The graph comes from the same seed's Zipf-SW run (one graph per seed).
  M3 drops   every test image's embedding moves downhill with noise (Langevin steps) at three
             noise levels fixed in advance: 0.25, 0.5 and 1 x the run's median ridge.
             Per object: share of drops that leave the valley, steps until they leave, the
             variety (entropy, bits) of the valley entered next, and the share of exits that
             go to a graph neighbour (chance = neighbours / 31).
  M4 data    the true transition table (Zipf-SW): entropy of what follows each object, and
             the chance it repeats, frequent against rare objects.
Usage (from the project folder):
  .venv/bin/python results/scripts/landscape_analysis.py --folder runs_sparse/baseline \
      --variant no_prior --out results/landscape/settings
Seeds 100 and above are refused unless --allow_test_seeds is given (step 2 of the plan).
"""
import argparse, csv, glob, json, math, os, sys
from collections import defaultdict
import numpy as np

ROOT = os.getcwd()
sys.path.insert(0, ROOT)
N_FREQ = 9          # frequent = objects 0-8 (config_sparse.yaml rare_rank_threshold)
NOISE = (0.25, 0.5, 1.0)
STEPS, LEAVE_RUN = 400, 5


# ------------------------------------------------------------------ landscape core
def log_weights(freq, sig, D):
    return np.log(freq) - D * np.log(sig)


def _sqdist(Z, mu):
    """Squared distances [n, K] without building an [n, K, D] array."""
    return np.maximum((Z * Z).sum(1)[:, None] + (mu * mu).sum(1)[None] - 2.0 * Z @ mu.T, 0.0)


def energy(Z, mu, sig, lw):
    """E for points Z [n, D]."""
    a = lw[None] - _sqdist(Z, mu) / (2 * sig[None] ** 2)
    m = a.max(1, keepdims=True)
    return -(m[:, 0] + np.log(np.exp(a - m).sum(1)))


def resp_grad(Z, mu, sig, lw):
    """Responsibilities [n, K] and dE/dz [n, D]."""
    a = lw[None] - _sqdist(Z, mu) / (2 * sig[None] ** 2)
    a -= a.max(1, keepdims=True)
    r = np.exp(a); r /= r.sum(1, keepdims=True)
    w = r / sig[None] ** 2                                            # [n, K]
    g = w.sum(1, keepdims=True) * Z - w @ mu                          # sum_k w_k (z - mu_k)
    return r, g


def ridges(mu, sig, lw, n_t=81):
    """Pairwise ridge [K, K]: max E on the segment minus E at the start (row) valley."""
    K = len(mu)
    t = np.linspace(0, 1, n_t)
    E0 = energy(mu, mu, sig, lw)
    R = np.full((K, K), np.nan)
    for k in range(K):
        seg = mu[k][None, None, :] * (1 - t)[None, :, None] + mu[:, None, :] * t[None, :, None]   # [K, n_t, D]
        E = energy(seg.reshape(-1, mu.shape[1]), mu, sig, lw).reshape(K, n_t)
        R[k] = E.max(1) - E0[k]
        R[k, k] = np.nan
    return R


def drops(Z0, mu, sig, lw, noise_T, rng, steps=STEPS):
    """Langevin drops. Returns start basin, exit step (-1 = stayed), next basin (-1 = none)."""
    eta = 0.05 * float(np.median(sig) ** 2)
    Z = Z0.copy()
    r, g = resp_grad(Z, mu, sig, lw)
    start = r.argmax(1)
    exit_step = np.full(len(Z), -1); nxt = np.full(len(Z), -1)
    away = np.zeros(len(Z), int); cand = np.full(len(Z), -1)
    for s in range(1, steps + 1):
        Z = Z - eta * g + math.sqrt(2 * eta * noise_T) * rng.standard_normal(Z.shape)
        r, g = resp_grad(Z, mu, sig, lw)          # one evaluation per step: basin now, slope for the next step
        b = r.argmax(1)
        live = exit_step < 0
        out = live & (b != start)
        same = out & (b == cand)
        away = np.where(same, away + 1, np.where(out, 1, 0))
        cand = np.where(out, b, -1)
        done = live & (away >= LEAVE_RUN)
        exit_step[done] = s - LEAVE_RUN + 1
        nxt[done] = cand[done]
    return start, exit_step, nxt


def _sqd(mu):
    return _sqdist(mu, mu)


def entropy_bits(counts):
    c = np.asarray(counts, float); c = c[c > 0]
    if c.sum() == 0:
        return float('nan')
    p = c / c.sum()
    return float(-(p * np.log2(p)).sum())


def spearman(a, b):
    from scipy.stats import spearmanr
    return float(spearmanr(a, b).correlation)


# ------------------------------------------------------------------ built-in check
def self_check():
    """A made-up 2D landscape with known answers. Must pass before any real run is read."""
    mu = np.array([[0., 0.], [3., 0.], [0., 6.]]); sig = np.ones(3)
    freq = np.array([0.6, 0.3, 0.1]); lw = log_weights(freq, sig, 2)
    R = ridges(mu, sig, lw)
    depth = np.nanmin(R, 1)
    assert depth[0] > depth[1] > 0, f'deeper valley for the more frequent object: {depth}'
    assert R[1, 0] < R[2, 0], f'nearer valleys share a lower ridge: {R}'
    rng = np.random.default_rng(0)
    Z0 = np.repeat(mu[:2], 300, axis=0) + 0.1 * rng.standard_normal((600, 2))
    _, ex, _ = drops(Z0, mu, sig, lw, noise_T=0.5 * np.nanmedian(R), rng=rng, steps=300)
    left0, left1 = (ex[:300] >= 0).mean(), (ex[300:] >= 0).mean()
    assert left1 > left0, f'drops leave the shallower valley more often: {left0:.2f} vs {left1:.2f}'
    print(f'self-check passed: depth {depth.round(2)}, ridge near {R[1, 0]:.2f} < far {R[2, 0]:.2f}, '
          f'left deep {left0:.2f} < left shallow {left1:.2f}')


# ------------------------------------------------------------------ reading a run
def embed_test_images(run_dir, cfg):
    import torch
    from model.holding_model import HoldingPlayEmbedder
    from data.sparse_play_dataset import load_feature_pools
    m = cfg['model']
    model = HoldingPlayEmbedder(n_classes=32, embed_dim=m['embed_dim'], hidden=m['hidden_dim'],
                                feature_dim=m['feature_dim'], projection_hidden=m['projection_hidden'],
                                context_window=m['context_window'], use_prior=False,
                                prior_mode=m['prior_mode'], prior_floor=m['prior_floor'])
    state = torch.load(os.path.join(run_dir, 'model_final.pt'), map_location='cpu', weights_only=True)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if unexpected or [k for k in missing if k.startswith('projection')]:
        raise RuntimeError(f'{run_dir}: weights do not fit the model ({missing}, {unexpected})')
    pools = load_feature_pools('test', cfg['data']['feature_cache_dir'])
    feats = torch.stack([pools[c] for c in range(32)]).float()       # [32, 100, 512]
    model.eval()
    with torch.no_grad():
        emb = model.projection(feats.reshape(-1, feats.shape[-1])).numpy()
    return emb.reshape(32, -1, emb.shape[-1])


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--folder', required=True)
    p.add_argument('--variant', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--allow_test_seeds', action='store_true')
    p.add_argument('--conditions', default='uniform,zipf,sw,zipf_sw',
                   help='comma list; Zipf-SW is always read for the graph')
    args = p.parse_args()
    self_check()
    import yaml
    cfg = yaml.safe_load(open(os.path.join(ROOT, 'config_sparse.yaml')))
    runs = []
    for f in sorted(glob.glob(os.path.join(args.folder, f'*_{args.variant}_s*', 'results.json'))):
        d = json.load(open(f))
        if d['variant'] != args.variant or d['naming_rate'] != 1.0:
            continue
        if d['condition'] not in args.conditions.split(',') and d['condition'] != 'zipf_sw':
            continue
        if d['seed'] >= 100 and not args.allow_test_seeds:
            sys.exit(f"refusing {d['run_name']}: seed {d['seed']} is a test seed (use --allow_test_seeds in step 2)")
        runs.append((os.path.dirname(f), d))
    print(f'runs: {len(runs)} from {args.folder} ({args.variant})')
    graph = {}
    for run_dir, d in runs:
        if d['condition'] == 'zipf_sw':
            T = np.load(os.path.join(run_dir, 'learned_stats.npz'))['transition_true']
            graph[d['seed']] = T
    os.makedirs(args.out, exist_ok=True)
    from multiprocessing import Pool
    obj_rows, pair_rows, drop_rows, data_rows = [], [], [], []
    jobs = [(run_dir, d, graph[d['seed']], cfg) for run_dir, d in runs]
    with Pool(min(16, len(jobs))) as pool:
        for o, pr, dr, da, msg in pool.imap_unordered(analyse_run, jobs):
            obj_rows += o; pair_rows += pr; drop_rows += dr; data_rows += da
            print(msg, flush=True)
    key = lambda r: (r.get('condition', ''), r['seed'], r.get('noise', 0), r.get('object', r.get('a', 0)), r.get('b', 0))
    for rows in (obj_rows, pair_rows, drop_rows, data_rows):
        rows.sort(key=key)
    for name, rows in (('objects', obj_rows), ('pairs', pair_rows), ('drops', drop_rows), ('data_transitions', data_rows)):
        with open(os.path.join(args.out, f'{name}.csv'), 'w', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    summarise(obj_rows, pair_rows, drop_rows, data_rows, args)


def analyse_run(job):
    """Everything for one run; runs in its own process."""
    import torch
    torch.set_num_threads(1)
    run_dir, d, Tg, cfg = job
    obj_rows, pair_rows, drop_rows, data_rows = [], [], [], []
    if True:
        st = np.load(os.path.join(run_dir, 'learned_stats.npz'))
        mu, freq = st['centroids'].astype(float), np.clip(st['freq_hat'].astype(float), 1e-6, None)
        freq /= freq.sum()
        emb = embed_test_images(run_dir, cfg).astype(float)            # [32, 100, 64]
        D = emb.shape[-1]
        sig = np.sqrt(((emb - emb.mean(1, keepdims=True)) ** 2).sum(-1).mean(1) / D)
        lw = log_weights(freq, sig, D)
        R = ridges(mu, sig, lw)
        sig_eq = np.full_like(sig, np.median(sig))
        R_eq = ridges(mu, sig_eq, log_weights(freq, sig_eq, D))
        link = ((Tg > 0) | (Tg.T > 0)) & ~np.eye(32, dtype=bool)
        cond, seed = d['condition'], d['seed']
        # M5 crowding: distance to the 3 nearest other valley centres, in units of the object's own
        # spread radius (sqrt(D) x width); and the share of those 3 that are in the same group
        dist = np.sqrt(_sqd(mu)); np.fill_diagonal(dist, np.inf)
        nn = np.argsort(dist, 1)[:, :3]
        crowd = np.take_along_axis(dist, nn, 1).mean(1) / (np.sqrt(D) * sig)
        same = ((nn < N_FREQ) == (np.arange(32) < N_FREQ)[:, None]).mean(1)
        for k in range(32):
            obj_rows.append(dict(condition=cond, seed=seed, object=k, freq_hat=freq[k], width=sig[k],
                                 depth=np.nanmin(R[k]), depth_equal_width=np.nanmin(R_eq[k]),
                                 neighbours=int(link[k].sum()), crowding=float(crowd[k]),
                                 nn_same_group=float(same[k])))
        sym = (R + R.T) / 2
        for k in range(32):
            for j in range(k + 1, 32):
                pair_rows.append(dict(condition=cond, seed=seed, a=k, b=j, ridge=sym[k, j], linked=int(link[k, j])))
        med = float(np.nanmedian(sym))
        rng = np.random.default_rng(seed)
        Z0 = emb.reshape(-1, D); label = np.repeat(np.arange(32), emb.shape[1])
        for c in NOISE:
            start, ex, nxt = drops(Z0, mu, sig, lw, c * med, rng)
            for k in range(32):
                mine = label == k
                left = mine & (ex >= 0)
                to_nb = [link[k, j] for j in nxt[left]]
                drop_rows.append(dict(condition=cond, seed=seed, noise=c, object=k,
                                      start_in_own=float((start[mine] == k).mean()),
                                      share_left=float(left.sum() / mine.sum()),
                                      median_steps=float(np.median(ex[left])) if left.any() else float('nan'),
                                      next_entropy_bits=entropy_bits(np.bincount(nxt[left], minlength=32)),
                                      exits_to_neighbour=float(np.mean(to_nb)) if to_nb else float('nan'),
                                      chance_neighbour=float(link[k].sum() / 31)))
        if cond == 'zipf_sw':
            T = st['transition_true']
            for k in range(32):
                data_rows.append(dict(seed=seed, object=k, next_entropy_bits=entropy_bits(T[k]),
                                      repeat=float(T[k, k]), freq_true=float(st['freq_true'][k])))
    return obj_rows, pair_rows, drop_rows, data_rows, f"  done {d['run_name']}: median ridge {med:.1f}"


def summarise(obj_rows, pair_rows, drop_rows, data_rows, args):
    out = []
    say = lambda s='': out.append(s)
    say(f'Landscape analysis (exploratory). Runs: {args.folder}, variant {args.variant}. '
        f'Files: objects.csv, pairs.csv, drops.csv, data_transitions.csv in {args.out}.')
    say('Frequent = objects 0-8, rare = 9-31. Means over seeds; per seed in the csv files.\n')
    conds = [c for c in ('uniform', 'zipf', 'sw', 'zipf_sw') if any(r['condition'] == c for r in obj_rows)]
    by = lambda rows, **kw: [r for r in rows if all(r[k] == v for k, v in kw.items())]
    mean = lambda xs: float(np.nanmean(xs)) if len(xs) else float('nan')
    say('M1. Depth of each valley (climb to the lowest straight-path ridge), in energy units')
    say(f"{'condition':10} {'depth freq':>10} {'depth rare':>10} {'rho(depth,freq)':>16} "
        f"{'rho, equal widths':>18} {'width freq':>10} {'width rare':>10}")
    for c in conds:
        rows = by(obj_rows, condition=c); seeds = sorted({r['seed'] for r in rows})
        rho = [spearman([r['depth'] for r in by(rows, seed=s)], [r['freq_hat'] for r in by(rows, seed=s)]) for s in seeds]
        rho_eq = [spearman([r['depth_equal_width'] for r in by(rows, seed=s)], [r['freq_hat'] for r in by(rows, seed=s)]) for s in seeds]
        say(f"{c:10} {mean([r['depth'] for r in rows if r['object'] < N_FREQ]):10.2f} "
            f"{mean([r['depth'] for r in rows if r['object'] >= N_FREQ]):10.2f} {mean(rho):16.2f} {mean(rho_eq):18.2f} "
            f"{mean([r['width'] for r in rows if r['object'] < N_FREQ]):10.3f} {mean([r['width'] for r in rows if r['object'] >= N_FREQ]):10.3f}")
    say('\nM2. Ridges between valleys: linked in the small-world graph against unlinked')
    say('The graph links objects with neighbouring numbers, and neighbouring numbers are often similar-looking')
    say('classes, so linked ridges are lower even without sequence training. The last column compares each')
    say('condition with Uniform training on the same seed (its graph is the same).')
    say(f"{'condition':10} {'linked':>8} {'unlinked':>9} {'difference':>11} {'seeds linked lower':>19} {'beyond Uniform':>15}")
    diff_by = {}
    for c in conds:
        rows = by(pair_rows, condition=c); seeds = sorted({r['seed'] for r in rows})
        L = [mean([r['ridge'] for r in by(rows, seed=s) if r['linked']]) for s in seeds]
        U = [mean([r['ridge'] for r in by(rows, seed=s) if not r['linked']]) for s in seeds]
        diff_by[c] = dict(zip(seeds, np.subtract(L, U)))
        beyond = [diff_by[c][s] - diff_by['uniform'][s] for s in seeds if 'uniform' in diff_by and s in diff_by['uniform']]
        say(f"{c:10} {mean(L):8.2f} {mean(U):9.2f} {mean(np.subtract(L, U)):11.2f} "
            f"{sum(l < u for l, u in zip(L, U)):>12d} of {len(seeds)} {mean(beyond):15.2f}")
    say('\nM3. Drops (Langevin, noise = level x median ridge, 400 steps), frequent | rare')
    say('"to neighbour": share of exits into a graph neighbour; "chance": the same if exits went to any other')
    say('valley at random (neighbours / 31), both for frequent | rare objects.')
    say(f"{'condition':10} {'noise':>5} {'left':>13} {'steps to leave':>17} {'next variety (bits)':>21} "
        f"{'to neighbour':>15} {'chance':>13}")
    for c in conds:
        for lv in NOISE:
            rows = by(drop_rows, condition=c, noise=lv)
            f_ = [r for r in rows if r['object'] < N_FREQ]; r_ = [r for r in rows if r['object'] >= N_FREQ]
            g = lambda rs, k: mean([x[k] for x in rs])
            say(f"{c:10} {lv:5.2f} {g(f_, 'share_left'):6.2f} |{g(r_, 'share_left'):5.2f} "
                f"{g(f_, 'median_steps'):8.0f} |{g(r_, 'median_steps'):6.0f} "
                f"{g(f_, 'next_entropy_bits'):10.2f} |{g(r_, 'next_entropy_bits'):8.2f} "
                f"{g(f_, 'exits_to_neighbour'):7.2f} |{g(r_, 'exits_to_neighbour'):5.2f} "
                f"{g(f_, 'chance_neighbour'):7.2f} |{g(r_, 'chance_neighbour'):5.2f}")
    say('\nM5. Crowding: distance to the 3 nearest other valley centres in units of the object\'s own spread')
    say('radius (lower = more crowded), and the share of those 3 in the same group (chance: frequent 8/31 = 0.26,')
    say('rare 22/31 = 0.71)')
    say(f"{'condition':10} {'crowding freq':>13} {'crowding rare':>13} {'rho(crowding,freq)':>19} "
        f"{'same group, freq':>17} {'same group, rare':>17}")
    for c in conds:
        rows = by(obj_rows, condition=c); seeds = sorted({r['seed'] for r in rows})
        rho = [spearman([r['crowding'] for r in by(rows, seed=s)], [r['freq_hat'] for r in by(rows, seed=s)]) for s in seeds]
        f_ = [r for r in rows if r['object'] < N_FREQ]; r_ = [r for r in rows if r['object'] >= N_FREQ]
        say(f"{c:10} {mean([r['crowding'] for r in f_]):13.3f} {mean([r['crowding'] for r in r_]):13.3f} "
            f"{mean(rho):19.2f} {mean([r['nn_same_group'] for r in f_]):17.2f} {mean([r['nn_same_group'] for r in r_]):17.2f}")
    if data_rows:
        say('\nM4. The data: what follows each object in the true Zipf-SW transition table')
        f_ = [r for r in data_rows if r['object'] < N_FREQ]; r_ = [r for r in data_rows if r['object'] >= N_FREQ]
        say(f"next-object variety (bits): frequent {mean([r['next_entropy_bits'] for r in f_]):.2f}, "
            f"rare {mean([r['next_entropy_bits'] for r in r_]):.2f}")
        say(f"chance of repeating itself:  frequent {mean([r['repeat'] for r in f_]):.3f}, "
            f"rare {mean([r['repeat'] for r in r_]):.3f}")
    text = '\n'.join(out)
    open(os.path.join(args.out, 'summary.txt'), 'w').write(text + '\n')
    print('\n' + text)


if __name__ == '__main__':
    main()
