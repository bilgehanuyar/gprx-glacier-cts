"""GPRX Gate 1: leave-glacier-out thermal-regime (temperate-ice fraction) mapping from GPR depth profiles. See GATE1_CRITERIA.txt."""
import sys, glob, json, os, numpy as np, pandas as pd, pyarrow.feather as pf, warnings; warnings.filterwarnings('ignore')
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import roc_auc_score, matthews_corrcoef
RUN = sys.argv[1]; SEEDS = [0, 1, 2]; C = '/home/claude/data/svalgpr/compact/'
L = pf.read_table('/home/claude/data/svalgpr/dl/thickness_cts_points.arrow').to_pandas()
NB = 20; rows = []
for f in sorted(glob.glob(C + '*.npz')):
    key = os.path.basename(f)[:-4]; z = np.load(f); lab = L[L.radar_key == key].reset_index(drop=True)
    amp = z['amp'].astype(np.float32); sc = z['scat'].astype(np.float32); mhz = float(str(z['antenna']).split(' ')[0])
    for i, r in lab.iterrows():
        H = r.thickness
        if not np.isfinite(H) or H < 15 or not np.isfinite(r.temperate_frac): continue
        hb = int(H / 0.5); top = int(0.1 * hb)
        s = sc[i, :hb]; a = amp[i, :hb]
        if np.isnan(s).mean() > 0.2: continue
        ref = np.nanmedian(s[top:max(top + 4, int(0.35 * hb))])          # upper-column reference (cold-ice assumption)
        sn = s - ref
        edges = np.linspace(0, hb, NB + 1).astype(int)
        fs = [np.nanmean(sn[edges[k]:max(edges[k + 1], edges[k] + 1)]) for k in range(NB)]
        fa = [np.nanmean(a[edges[k]:max(edges[k + 1], edges[k] + 1)]) for k in range(NB)]
        # B2 inputs: smoothed normalised scattering in the evaluable column (10 m below surface .. 2 m above bed)
        sm = pd.Series(sn).rolling(10, center=True, min_periods=3).mean().values
        lo, hi = min(20, hb - 6), hb - 4
        rows.append(dict(key=key, glacier=key.split('-')[0], trace=i, H=H, mhz=mhz, y=float(r.temperate_frac),
                         unc=float(r.temperate_user_nmad) / H if np.isfinite(r.temperate_user_nmad) else np.nan,
                         **{f's{k}': fs[k] for k in range(NB)}, **{f'a{k}': fa[k] for k in range(NB)},
                         b2col=sm[lo:hi].astype(np.float32)))
D = pd.DataFrame(rows); D['yb'] = (D.y >= 0.05).astype(int)
print('traces', len(D), 'profiles', D.key.nunique(), 'glaciers', D.glacier.nunique(), flush=True)
print(D.groupby('glacier').agg(n=('y', 'size'), frac=('y', 'mean'), pos=('yb', 'mean'), mhz=('mhz', 'first')).round(2).to_string(), flush=True)
if os.environ.get('DRY'): print(D.head(3).T.head(12)); sys.exit()
FM = ['H', 'mhz'] + [f's{k}' for k in range(NB)] + [f'a{k}' for k in range(NB)]

def b2_pred(df, tau):
    return np.array([np.nanmean(c > tau) if len(c) else 0.0 for c in df.b2col])

def fit_b2(tr):
    best = None
    for tau in np.arange(0.0, 1.5, 0.05):
        p = b2_pred(tr, tau); e = (tr.assign(p=p, e=lambda d: (d.p - d.y).abs()).groupby('glacier').e.mean().mean())
        if best is None or e < best[0]: best = (e, tau)
    return best[1]

def gbm(seed): return HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=50, l2_regularization=1.0, random_state=seed)

def sub_by_glacier(tr, seed, cap=2000):
    idx = np.concatenate([g.sample(min(len(g), cap), random_state=seed).index.values for _, g in tr.groupby('glacier')])
    return tr.loc[idx]

res = {}
for seed in SEEDS:
    P = {k: np.zeros(len(D)) for k in ('B0', 'B1', 'B2', 'M', 'Mshuf')}
    for g in sorted(D.glacier.unique()):
        te = D.glacier == g; tr = D[~te]; ts = sub_by_glacier(tr, seed)
        P['B0'][te.values] = tr.groupby('glacier').y.mean().mean()
        m1 = gbm(seed).fit(ts[['H', 'mhz']], ts.y); P['B1'][te.values] = np.clip(m1.predict(D.loc[te, ['H', 'mhz']]), 0, 1)
        tau = fit_b2(sub_by_glacier(tr, seed, 400)); P['B2'][te.values] = b2_pred(D[te], tau)
        m = gbm(seed).fit(ts[FM], ts.y); P['M'][te.values] = np.clip(m.predict(D.loc[te, FM]), 0, 1)
        ysh = np.random.default_rng(seed + 7).permutation(ts.y.values)
        ms = gbm(seed).fit(ts[FM], ysh); P['Mshuf'][te.values] = np.clip(ms.predict(D.loc[te, FM]), 0, 1)
        print('seed', seed, 'glacier', g, 'tau', round(tau, 2), flush=True)
    E = pd.DataFrame({k: (P[k] - D.y.values) for k in P}).abs(); E['glacier'] = D.glacier.values
    per = E.groupby('glacier').mean()
    mae = per.mean().to_dict()
    auc = {}
    for k in P:
        a = [roc_auc_score(D.yb[D.glacier == g], P[k][(D.glacier == g).values]) for g in per.index if D.yb[D.glacier == g].nunique() == 2]
        auc[k] = float(np.mean(a))
    nb = int((D.groupby('glacier').yb.nunique() == 2).sum())
    best = min(('B0', 'B1', 'B2'), key=lambda k: mae[k])
    rng = np.random.default_rng(seed); gl = per.index.values; diffs = []
    for _ in range(1000):
        s = rng.choice(gl, len(gl)); diffs.append(per.loc[s, 'M'].mean() - per.loc[s, best].mean())
    res[seed] = dict(mae=mae, auc_macro=auc, n_glaciers_auc=nb, best_baseline=best, rel=mae['M'] / mae[best],
                     d_ci=[float(np.quantile(diffs, .025)), float(np.quantile(diffs, .975))], per_glacier_mae=per.round(4).to_dict())
    print('RESULT seed', seed, json.dumps({k: res[seed][k] for k in ('mae', 'auc_macro', 'best_baseline', 'rel', 'd_ci')}), flush=True)
    json.dump(res, open(f'{RUN}/gate1_results.json', 'w'), indent=1)
    if seed == 0:
        pd.DataFrame({'glacier': D.glacier, 'key': D.key, 'y': D.y, 'unc': D.unc, **{k: P[k] for k in P}}).to_parquet(f'{RUN}/preds_seed0.parquet')
