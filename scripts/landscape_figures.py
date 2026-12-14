"""Figures and a drop animation for the landscape analysis (exploratory), Uniform against
Zipf + small-world training only.

Reads the csv files written by landscape_analysis.py (summary figure, all seeds) and, for the
illustration, recomputes one seed's landscape and drop paths with the same functions.
Writes
  <out>/figures/l1_landscape_slices.png   a flat slice through each 64-D landscape (one seed)
  <out>/figures/l2_landscape_summary.png  depth, dwell, ridges and exits, every seed
  results/landscape_drops.html            the animation (drop paths are real 64-D paths,
                                           drawn on the slice's plane)
Usage (from the project folder):
  .venv/bin/python results/scripts/landscape_figures.py --folder runs_sparse/baseline \
      --variant no_prior --tables results/landscape/settings --seed 0
"""
import argparse, base64, csv, io, json, os, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = os.getcwd()
sys.path.insert(0, os.path.join(ROOT, 'results', 'scripts'))
sys.path.insert(0, ROOT)
import landscape_analysis as LA      # noqa: E402

CONDS = ['uniform', 'zipf_sw']
LAB = {'uniform': 'Uniform training', 'zipf_sw': 'Zipf + small-world training'}
SURF, INK, INK2, MUTED, GRID, AXIS = '#fcfcfb', '#0b0b0b', '#52514e', '#898781', '#e1e0d9', '#c3c2b7'
FREQ_C, FREQ_L, RARE_C, RARE_L = '#2a78d6', '#9ec5f4', '#eb6834', '#f3b293'
plt.rcParams.update({
    'figure.facecolor': SURF, 'axes.facecolor': SURF, 'savefig.facecolor': SURF,
    'axes.edgecolor': AXIS, 'axes.labelcolor': INK2, 'xtick.color': MUTED, 'ytick.color': MUTED,
    'xtick.labelcolor': INK2, 'ytick.labelcolor': INK2, 'text.color': INK,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True,
    'grid.color': GRID, 'grid.linewidth': 0.6, 'axes.axisbelow': True,
    'font.size': 10, 'axes.titlesize': 11, 'axes.titleweight': 'bold', 'font.family': 'sans-serif'})


def read_csv(path):
    rows = list(csv.DictReader(open(path)))
    for r in rows:
        for k, v in r.items():
            if k != 'condition':
                r[k] = float(v)
    return rows


def run_for(folder, variant, cond, seed):
    d = os.path.join(folder, f'{cond}_r100_{variant}_s{seed}')
    if seed >= 100:
        sys.exit('this illustration uses settings seeds only')
    return d, json.load(open(os.path.join(d, 'results.json')))


def landscape(run_dir, cfg):
    st = np.load(os.path.join(run_dir, 'learned_stats.npz'))
    mu = st['centroids'].astype(float)
    freq = np.clip(st['freq_hat'].astype(float), 1e-6, None); freq /= freq.sum()
    emb = LA.embed_test_images(run_dir, cfg).astype(float)
    D = emb.shape[-1]
    sig = np.sqrt(((emb - emb.mean(1, keepdims=True)) ** 2).sum(-1).mean(1) / D)
    return mu, sig, LA.log_weights(freq, sig, D), emb


def slice_and_paths(mu, sig, lw, emb, link, noise_levels, rng, per_object=4, steps=200, every=2):
    centre = mu.mean(0)
    U, S, Vt = np.linalg.svd(mu - centre, full_matrices=False)
    P = Vt[:2]                                              # plane of the two main directions
    proj = lambda Z: (Z - centre) @ P.T
    pm = proj(mu)
    pick = np.concatenate([np.arange(k * emb.shape[1], k * emb.shape[1] + per_object) for k in range(32)])
    Z0 = emb.reshape(-1, emb.shape[-1])[pick]
    pz = proj(Z0)
    lo, hi = np.minimum(pm.min(0), pz.min(0)), np.maximum(pm.max(0), pz.max(0))
    pad = 0.12 * (hi - lo); lo, hi = lo - pad, hi + pad
    G = 160
    xs, ys = np.linspace(lo[0], hi[0], G), np.linspace(lo[1], hi[1], G)
    XX, YY = np.meshgrid(xs, ys)
    grid = centre + XX.reshape(-1, 1) * P[0] + YY.reshape(-1, 1) * P[1]
    E = LA.energy(grid, mu, sig, lw).reshape(G, G)
    B = LA.resp_grad(grid, mu, sig, lw)[0].argmax(1).reshape(G, G)
    R = LA.ridges(mu, sig, lw)
    med = float(np.nanmedian((R + R.T) / 2))
    paths = {}
    eta = 0.05 * float(np.median(sig) ** 2)
    for c in noise_levels:
        Z = Z0.copy(); r, g = LA.resp_grad(Z, mu, sig, lw)
        frames, basins = [proj(Z)], [r.argmax(1)]
        for s in range(1, steps + 1):
            Z = Z - eta * g + np.sqrt(2 * eta * c * med) * rng.standard_normal(Z.shape)
            r, g = LA.resp_grad(Z, mu, sig, lw)
            if s % every == 0:
                frames.append(proj(Z)); basins.append(r.argmax(1))
        paths[c] = (np.stack(frames), np.stack(basins))
    start_obj = np.repeat(np.arange(32), per_object)
    return dict(pm=pm, lo=lo, hi=hi, E=E, B=B, paths=paths, start_obj=start_obj, link=link, med=med)


def background_png(sl, w=640):
    """The slice: energy as shade (dark = low = deep), valley borders as thin lines."""
    E = sl['E']; lo_e, hi_e = np.percentile(E, 2), np.percentile(E, 70)
    fig = plt.figure(figsize=(w / 100, w / 100), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1]); ax.axis('off')
    ext = [sl['lo'][0], sl['hi'][0], sl['lo'][1], sl['hi'][1]]
    ax.imshow(np.clip(E, lo_e, hi_e), origin='lower', extent=ext, cmap='Greys_r', alpha=0.55, aspect='auto',
              interpolation='bilinear')
    B = sl['B']
    edge = np.zeros_like(B, bool); edge[:, 1:] |= B[:, 1:] != B[:, :-1]; edge[1:, :] |= B[1:, :] != B[:-1, :]
    ax.imshow(np.ma.masked_where(~edge, edge), origin='lower', extent=ext, cmap='Greys', vmin=0, vmax=1.6,
              alpha=0.6, aspect='auto', interpolation='nearest')
    ax.set_xlim(ext[0], ext[1]); ax.set_ylim(ext[2], ext[3])
    buf = io.BytesIO(); fig.savefig(buf, format='png', facecolor='#f4f5f2'); plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--folder', required=True); p.add_argument('--variant', required=True)
    p.add_argument('--tables', required=True); p.add_argument('--seed', type=int, default=0)
    args = p.parse_args()
    import yaml
    cfg = yaml.safe_load(open(os.path.join(ROOT, 'config_sparse.yaml')))
    figdir = os.path.join(args.tables, 'figures'); os.makedirs(figdir, exist_ok=True)

    # ---------------- one seed: slices and drop paths
    zsw_dir, _ = run_for(args.folder, args.variant, 'zipf_sw', args.seed)
    Tg = np.load(os.path.join(zsw_dir, 'learned_stats.npz'))['transition_true']
    link = ((Tg > 0) | (Tg.T > 0)) & ~np.eye(32, dtype=bool)
    slices = {}
    for c in CONDS:
        run_dir, meta = run_for(args.folder, args.variant, c, args.seed)
        mu, sig, lw, emb = landscape(run_dir, cfg)
        slices[c] = slice_and_paths(mu, sig, lw, emb, link, LA.NOISE, np.random.default_rng(args.seed))

    fig, axes = plt.subplots(1, 2, figsize=(12, 6.2))
    for ax, c in zip(axes, CONDS):
        sl = slices[c]; ext = [sl['lo'][0], sl['hi'][0], sl['lo'][1], sl['hi'][1]]
        E = sl['E']; ax.imshow(np.clip(E, np.percentile(E, 2), np.percentile(E, 70)), origin='lower', extent=ext,
                               cmap='Greys_r', alpha=0.55, aspect='auto', interpolation='bilinear')
        for a in range(32):
            for b in range(a + 1, 32):
                if sl['link'][a, b]:
                    ax.plot(*zip(sl['pm'][a], sl['pm'][b]), color=INK2, lw=0.6, alpha=0.5, zorder=2)
        pm = sl['pm']
        ax.scatter(pm[9:, 0], pm[9:, 1], s=46, facecolor=SURF, edgecolor=RARE_C, linewidth=1.8, zorder=3, label='rare object')
        ax.scatter(pm[:9, 0], pm[:9, 1], s=70, color=FREQ_C, edgecolor=SURF, linewidth=1.5, zorder=4, label='frequent object')
        ax.set_title(LAB[c]); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        ax.set_xlabel('first main direction of the prototypes'); ax.set_ylabel('second main direction')
    axes[0].legend(frameon=False, fontsize=9, loc='upper left')
    fig.suptitle('A flat slice through the learner\'s 64-dimensional landscape (one settings seed)', x=0.01, ha='left',
                 fontweight='bold', fontsize=12)
    fig.text(0.01, 0.925, f'Darker = lower energy = more probable. Lines join objects linked in the small-world graph. '
             f'Seed {args.seed}; the picture is a slice, every measure is computed in all 64 dimensions.',
             color=INK2, fontsize=9)
    fig.text(0.01, 0.005, f'Source: {args.folder}/<condition>_r100_{args.variant}_s{args.seed}: learned_stats.npz '
             '(prototypes, learned frequencies), model_final.pt (test-image spreads).', fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 0.91)); fig.savefig(os.path.join(figdir, 'l1_landscape_slices.png'), dpi=200)
    plt.close(fig)

    # ---------------- all seeds: summary
    objs = [r for r in read_csv(os.path.join(args.tables, 'objects.csv')) if r['condition'] in CONDS]
    pairs = [r for r in read_csv(os.path.join(args.tables, 'pairs.csv')) if r['condition'] in CONDS]
    drops = [r for r in read_csv(os.path.join(args.tables, 'drops.csv')) if r['condition'] in CONDS]
    seeds = sorted({int(r['seed']) for r in objs})
    sel = lambda rows, **kw: [r for r in rows if all(r[k] == v for k, v in kw.items())]
    grp = lambda rows, freq: [r for r in rows if (r['object'] < 9) == freq]
    fig, axes = plt.subplots(1, 4, figsize=(14, 4.3))
    X = {'uniform': 0, 'zipf_sw': 1}
    rng = np.random.default_rng(1)

    def pairdots(ax, getter, title, ylab, fmt='{:.1f}'):
        for c in CONDS:
            for j, (freq, col, light) in enumerate(((True, FREQ_C, FREQ_L), (False, RARE_C, RARE_L))):
                ys = [getter(c, s, freq) for s in seeds]
                x = X[c] + (-0.12 if freq else 0.12)
                ax.scatter(x + rng.uniform(-0.03, 0.03, len(ys)), ys, s=16, color=light, linewidth=0, zorder=2)
                ax.scatter([x], [np.mean(ys)], s=60, color=col, edgecolor=SURF, linewidth=1.5, zorder=3)
                ax.annotate(fmt.format(np.mean(ys)), (x, np.mean(ys)), xytext=(0, 9), textcoords='offset points',
                            ha='center', fontsize=8, color=col, fontweight='bold')
        ax.set_xticks([0, 1], ['Uniform', 'Zipf + SW']); ax.set_xlim(-0.5, 1.5); ax.grid(axis='x', visible=False)
        ax.set_title(title); ax.set_ylabel(ylab)

    pairdots(axes[0], lambda c, s, f: np.mean([r['depth'] for r in grp(sel(objs, condition=c, seed=s), f)]),
             'Valley depth', 'climb to leave (energy units)')
    pairdots(axes[1], lambda c, s, f: np.nanmean([r['median_steps'] for r in grp(sel(drops, condition=c, seed=s, noise=0.25), f)]),
             'How long a drop stays', 'steps until it leaves (low noise)')
    for c in CONDS:
        diffs = []
        for s in seeds:
            rs = sel(pairs, condition=c, seed=s)
            diffs.append(np.mean([r['ridge'] for r in rs if r['linked']]) - np.mean([r['ridge'] for r in rs if not r['linked']]))
        axes[2].scatter(X[c] + rng.uniform(-0.03, 0.03, len(diffs)), diffs, s=16, color='#b9bdb7', linewidth=0, zorder=2)
        axes[2].scatter([X[c]], [np.mean(diffs)], s=60, color=INK2, edgecolor=SURF, linewidth=1.5, zorder=3)
        axes[2].annotate(f'{np.mean(diffs):.2f}', (X[c], np.mean(diffs)), xytext=(10, 0), textcoords='offset points',
                         va='center', fontsize=8, color=INK, fontweight='bold')
    axes[2].axhline(0, color=INK2, lw=0.8); axes[2].set_xticks([0, 1], ['Uniform', 'Zipf + SW'])
    axes[2].set_xlim(-0.5, 1.5); axes[2].grid(axis='x', visible=False)
    axes[2].set_title('Channels'); axes[2].set_ylabel('ridge: linked minus unlinked')
    pairdots(axes[3], lambda c, s, f: np.nanmean([r['exits_to_neighbour'] for r in grp(sel(drops, condition=c, seed=s, noise=0.25), f)]),
             'Exits into a linked valley', 'share of exits (low noise)', fmt='{:.2f}')
    chance = np.mean([r['chance_neighbour'] for r in drops])
    axes[3].axhline(chance, color=INK2, lw=0.8, ls=(0, (4, 3)))
    axes[3].text(1.45, chance, f'chance {chance:.2f}', ha='right', va='bottom', fontsize=8, color=INK2)
    handles = [plt.Line2D([], [], color=FREQ_C, marker='o', lw=0, label='frequent objects (0–8)'),
               plt.Line2D([], [], color=RARE_C, marker='o', lw=0, label='rare objects (9–31)'),
               plt.Line2D([], [], color=INK2, marker='o', lw=0, label='all pairs (channels)')]
    fig.suptitle('Landscape measures, Uniform against Zipf + small-world training (settings seeds 0–3)', x=0.01,
                 ha='left', fontweight='bold', fontsize=12)
    fig.legend(handles=handles, loc='upper left', bbox_to_anchor=(0.01, 0.93), ncol=3, frameon=False, fontsize=9)
    fig.text(0.01, 0.005, f'Source: {args.tables}/objects.csv, pairs.csv, drops.csv (landscape_analysis.py). '
             'Small dots: seeds; large dots: mean. Exploratory, n = 4 seeds.', fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 0.88)); fig.savefig(os.path.join(figdir, 'l2_landscape_summary.png'), dpi=200)
    plt.close(fig)

    # ---------------- animation data
    data = {'seed': args.seed, 'noise': list(LA.NOISE), 'conds': {}}
    for c in CONDS:
        sl = slices[c]
        data['conds'][c] = {
            'label': LAB[c], 'lo': [round(float(v), 4) for v in sl['lo']], 'hi': [round(float(v), 4) for v in sl['hi']],
            'bg': background_png(sl), 'protos': np.round(sl['pm'], 3).tolist(),
            'start': sl['start_obj'].tolist(),
            'paths': {str(n): np.round(sl['paths'][n][0], 3).tolist() for n in LA.NOISE},
            'basins': {str(n): sl['paths'][n][1].tolist() for n in LA.NOISE}}
    tpl = open(os.path.join(ROOT, 'results', 'scripts', 'landscape_drops_template.html')).read()
    html = tpl.replace('/*DATA*/null', json.dumps(data, separators=(',', ':')))
    out = os.path.join(ROOT, 'results', 'landscape_drops.html')
    open(out, 'w').write(html)
    print('written:', os.listdir(figdir), out, f'{os.path.getsize(out) / 1e6:.1f} MB')


if __name__ == '__main__':
    main()
