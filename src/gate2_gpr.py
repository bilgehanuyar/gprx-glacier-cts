"""GPRX Gate 2 (PREREG_v1.txt, sha256 18194c93...). Leave-glacier-out thermal-regime mapping with stronger baselines,
cross-frequency transfer, glacier-level agreement and uncertainty vs inter-interpreter spread."""
import sys, glob, json, os, numpy as np, pandas as pd, pyarrow.feather as pf, warnings; warnings.filterwarnings('ignore')
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score
from scipy.stats import spearmanr
RUN = sys.argv[1]; SEEDS = [int(s) for s in (sys.argv[2] if len(sys.argv) > 2 else '0,1,2').split(',')]
C = '/home/claude/data/svalgpr/compact/'; NB = 20; WIN = (10, 20, 40)          # smoothing windows in 0.5 m cells = 5/10/20 m
L = pf.read_table('/home/claude/data/svalgpr/dl/thickness_cts_points.arrow').to_pandas()
rows, cols = [], {w: [] for w in WIN}
for f in sorted(glob.glob(C + '*.npz')):
    key = os.path.basename(f)[:-4]; z = np.load(f); lab = L[L.radar_key == key].reset_index(drop=True)
    amp = z['amp'].astype(np.float32); sc = z['scat'].astype(np.float32); mhz = float(str(z['antenna']).split(' ')[0])
    for i, r in lab.iterrows():
        H = r.thickness
        if not np.isfinite(H) or H < 15 or not np.isfinite(r.temperate_frac): continue
        hb = int(H / 0.5); top = int(0.1 * hb); s = sc[i, :hb]; a = amp[i, :hb]
        if np.isnan(s).mean() > 0.2: continue
        sn = s - np.nanmedian(s[top:max(top + 4, int(0.35 * hb))])
        e = np.linspace(0, hb, NB + 1).astype(int)
        fs = [np.nanmean(sn[e[k]:max(e[k + 1], e[k] + 1)]) for k in range(NB)]; fa = [np.nanmean(a[e[k]:max(e[k + 1], e[k] + 1)]) for k in range(NB)]
        lo, hi = min(20, hb - 6), hb - 4
        for w in WIN: cols[w].append(pd.Series(sn).rolling(w, center=True, min_periods=3).mean().values[lo:hi].astype(np.float32))
        rows.append(dict(key=key, glacier=key.split('-')[0], H=H, mhz=mhz, y=float(r.temperate_frac),
                         unc=float(r.temperate_user_nmad) / H if np.isfinite(r.temperate_user_nmad) else np.nan,
                         iqr_half=(float(r.temperate_upper) - float(r.temperate_lower)) / 2 / H,
                         **{f's{k}': fs[k] for k in range(NB)}, **{f'a{k}': fa[k] for k in range(NB)}))
D = pd.DataFrame(rows); D['yb'] = (D.y >= 0.05).astype(int); G = D.glacier.values
print('traces', len(D), 'glaciers', D.glacier.nunique(), flush=True)
FS = [f's{k}' for k in range(NB)]; FA = [f'a{k}' for k in range(NB)]; FM = ['H', 'mhz'] + FS + FA
TAUS = np.arange(0.0, 1.5, 0.05)

def b2(idx, tau, w): return np.array([np.nanmean(cols[w][i] > tau) if len(cols[w][i]) else 0.0 for i in idx])
def macro_mae(p, idx): return pd.Series(np.abs(p - D.y.values[idx])).groupby(G[idx]).mean().mean()

def fit_b2(idx, wins=(20,), per_freq=False):
    """returns dict freq->(tau,w) ('all' key = pooled)"""
    out = {}
    groups = [('all', idx)] + ([(f, idx[D.mhz.values[idx] == f]) for f in np.unique(D.mhz.values[idx])] if per_freq else [])
    for name, ii in groups:
        best = min(((macro_mae(b2(ii, t, w), ii), t, w) for w in wins for t in TAUS), key=lambda x: x[0]); out[name] = best[1:]
    return out

def pred_b2(params, idx):
    p = np.zeros(len(idx))
    for j, i in enumerate(idx):
        t, w = params.get(D.mhz.values[i], params['all']); c = cols[w][i]; p[j] = np.nanmean(c > t) if len(c) else 0.0
    return p

def sub(idx, seed, cap):
    rng = np.random.default_rng(seed); out = []
    for g in np.unique(G[idx]):
        ii = idx[G[idx] == g]; out.append(rng.choice(ii, min(len(ii), cap), replace=False))
    return np.concatenate(out)

def gbm(seed, **kw): return HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=50, l2_regularization=1.0, random_state=seed, **kw)

def ridge_fit(ts):
    X, y, g = D.loc[ts, FM].values, D.y.values[ts], G[ts]; best = None
    for al in (0.1, 1, 10, 100):
        err = []
        for a, b in GroupKFold(5).split(X, y, g):
            m = make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), Ridge(alpha=al)).fit(X[a], y[a])
            err.append(pd.Series(np.abs(np.clip(m.predict(X[b]), 0, 1) - y[b])).groupby(g[b]).mean().mean())
        if best is None or np.mean(err) < best[0]: best = (np.mean(err), al)
    return make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), Ridge(alpha=best[1])).fit(X, y)

def run_split(tr, te, seed, full=True):
    ts = sub(tr, seed, 2000); P = {}
    P['B0'] = np.full(len(te), pd.Series(D.y.values[tr]).groupby(G[tr]).mean().mean())
    P['B1'] = np.clip(gbm(seed).fit(D.loc[ts, ['H', 'mhz']], D.y.values[ts]).predict(D.loc[te, ['H', 'mhz']]), 0, 1)
    tb = sub(tr, seed, 400)
    P['B2'] = pred_b2(fit_b2(tb, (20,), False), te)
    P['B2f'] = pred_b2(fit_b2(tb, WIN, True), te)
    P['B3'] = np.clip(ridge_fit(ts).predict(D.loc[te, FM].values), 0, 1)
    P['M'] = np.clip(gbm(seed).fit(D.loc[ts, FM], D.y.values[ts]).predict(D.loc[te, FM]), 0, 1)
    if full:
        P['M_scat'] = np.clip(gbm(seed).fit(D.loc[ts, ['H', 'mhz'] + FS], D.y.values[ts]).predict(D.loc[te, ['H', 'mhz'] + FS]), 0, 1)
        P['M_amp'] = np.clip(gbm(seed).fit(D.loc[ts, ['H', 'mhz'] + FA], D.y.values[ts]).predict(D.loc[te, ['H', 'mhz'] + FA]), 0, 1)
        q25 = gbm(seed, loss='quantile', quantile=0.25).fit(D.loc[ts, FM], D.y.values[ts]).predict(D.loc[te, FM])
        q75 = gbm(seed, loss='quantile', quantile=0.75).fit(D.loc[ts, FM], D.y.values[ts]).predict(D.loc[te, FM])
        P['iqr_w'] = q75 - q25
    return P

def summarise(P, te, seed, methods):
    per = pd.DataFrame({k: np.abs(P[k] - D.y.values[te]) for k in methods}); per['g'] = G[te]; per = per.groupby('g').mean()
    mae = per.mean().to_dict(); auc = {}
    for k in methods:
        a = [roc_auc_score(D.yb.values[te][G[te] == g], P[k][G[te] == g]) for g in per.index if len(np.unique(D.yb.values[te][G[te] == g])) == 2]
        auc[k] = float(np.mean(a))
    base = [k for k in methods if k.startswith('B')]; best = min(base, key=lambda k: mae[k]); bestA = max(base, key=lambda k: auc[k])
    rng = np.random.default_rng(seed); gl = per.index.values; dm, da = [], []
    for _ in range(1000):
        s = rng.choice(gl, len(gl)); dm.append(per.loc[s, 'M'].mean() - per.loc[s, best].mean())
        ss = [g for g in s if len(np.unique(D.yb.values[te][G[te] == g])) == 2]
        if len(ss) >= 3:
            fa = lambda k: np.mean([roc_auc_score(D.yb.values[te][G[te] == g], P[k][G[te] == g]) for g in ss])
            if _ < 300: da.append(fa('M') - fa(bestA))
    return dict(mae=mae, auc=auc, best_mae=best, rel=mae['M'] / mae[best], dmae_ci=[float(np.quantile(dm, .025)), float(np.quantile(dm, .975))],
                best_auc=bestA, dauc=auc['M'] - auc[bestA], dauc_ci=[float(np.quantile(da, .025)), float(np.quantile(da, .975))] if da else None,
                per_glacier=per.round(4).to_dict())

R = {}
allidx = np.arange(len(D))
for seed in SEEDS:
    P = {}
    for g in np.unique(G):
        te = allidx[G == g]; tr = allidx[G != g]; p = run_split(tr, te, seed)
        for k, v in p.items(): P.setdefault(k, np.zeros(len(D)))[te] = v
        print('seed', seed, 'lgo', g, flush=True)
    M_ = ['B0', 'B1', 'B2', 'B2f', 'B3', 'M', 'M_scat', 'M_amp']
    out = summarise(P, allidx, seed, M_)
    gl = pd.DataFrame({'y': D.y, 'p': P['M'], 'g': G}).groupby('g').mean()
    out['H4_spearman_glacier'] = float(spearmanr(gl.y, gl.p).correlation)
    ok = np.isfinite(D.unc.values)
    out['H5_spearman_iqrw_vs_human'] = float(spearmanr(P['iqr_w'][ok], D.unc.values[ok]).correlation)
    out['H5_spearman_abs_err_vs_human'] = float(spearmanr(np.abs(P['M'] - D.y.values)[ok], D.unc.values[ok]).correlation)
    out['within_consensus_iqr'] = float(np.mean(np.abs(P['M'] - D.y.values) <= D.iqr_half.values))
    # H3 cross-frequency
    f25 = D.mhz.values == 25
    for name, tr, te in (('25->50/100', allidx[f25], allidx[~f25]), ('50/100->25', allidx[~f25], allidx[f25])):
        p = run_split(tr, te, seed, full=False); out[f'H3_{name}'] = summarise(p, te, seed, ['B0', 'B1', 'B2', 'B2f', 'B3', 'M'])
        print('seed', seed, name, flush=True)
    R[seed] = out
    print('RESULT', seed, json.dumps({k: (v if not isinstance(v, dict) or k.startswith('H3') is False else None) for k, v in out.items() if k not in ('per_glacier',)}, default=str)[:3000], flush=True)
    json.dump(R, open(f'{RUN}/gate2_results.json', 'w'), indent=1, default=float)
    if seed == SEEDS[0]: pd.DataFrame({'glacier': G, 'y': D.y, 'unc': D.unc, **P}).to_parquet(f'{RUN}/gate2_preds_seed{seed}.parquet')
