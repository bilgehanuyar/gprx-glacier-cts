"""GPRX Phase 3 (PREREG_v2_phase3.txt, sha256 dce4cf9e...): P1 end-to-end with automatic bed picking, P2 frequency standardisation."""
import sys, glob, json, os, numpy as np, pandas as pd, pyarrow.feather as pf, warnings; warnings.filterwarnings('ignore')
from numpy.lib.stride_tricks import sliding_window_view as swv
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
from scipy.ndimage import uniform_filter1d, median_filter
RUN = sys.argv[1]; SEEDS = [int(s) for s in sys.argv[2].split(',')]; PART = sys.argv[3] if len(sys.argv) > 3 else 'P1P2'
C = '/home/claude/data/svalgpr/compact/'; NB = 20; WIN = (10, 20, 40); NG = 640
L = pf.read_table('/home/claude/data/svalgpr/dl/thickness_cts_points.arrow').to_pandas()
AMP, SC, META = [], [], []
for f in sorted(glob.glob(C + '*.npz')):
    key = os.path.basename(f)[:-4]; z = np.load(f); lab = L[L.radar_key == key].reset_index(drop=True)
    amp = z['amp'].astype(np.float32); sc = z['scat'].astype(np.float32); mhz = float(str(z['antenna']).split(' ')[0]); md = float(z['maxdepth'])
    for i, r in lab.iterrows():
        H = r.thickness
        if not np.isfinite(H) or H < 15 or not np.isfinite(r.temperate_frac) or np.isnan(sc[i, :int(H / 0.5)]).mean() > 0.2: continue
        AMP.append(amp[i]); SC.append(sc[i]); META.append(dict(key=key, glacier=key.split('-')[0], dist=r.distance, H=H, mhz=mhz, maxd=md, y=float(r.temperate_frac)))
AMP = np.vstack(AMP); SC = np.vstack(SC); D = pd.DataFrame(META); G = D.glacier.values; N = len(D)
print('traces', N, flush=True)

def feats(i, H):
    hb = max(int(H / 0.5), 30); hb = min(hb, NG); top = int(0.1 * hb); s = SC[i, :hb]; a = AMP[i, :hb]
    sn = s - np.nanmedian(s[top:max(top + 4, int(0.35 * hb))]); e = np.linspace(0, hb, NB + 1).astype(int)
    fs = [np.nanmean(sn[e[k]:max(e[k + 1], e[k] + 1)]) for k in range(NB)]; fa = [np.nanmean(a[e[k]:max(e[k + 1], e[k] + 1)]) for k in range(NB)]
    lo, hi = min(20, hb - 6), hb - 4
    cols = {w: pd.Series(sn).rolling(w, center=True, min_periods=3).mean().values[lo:hi].astype(np.float32) for w in WIN}
    return fs, fa, cols

def build(Hvec):
    F = np.zeros((N, 2 + 2 * NB), np.float32); COLS = {w: [None] * N for w in WIN}
    for i in range(N):
        fs, fa, cols = feats(i, Hvec[i]); F[i] = [Hvec[i], D.mhz.values[i]] + fs + fa
        for w in WIN: COLS[w][i] = cols[w]
    return F, COLS

F0, COLS0 = build(D.H.values); print('oracle features built', flush=True)
TAUS = np.arange(0.0, 1.5, 0.05)
def b2p(COLS, idx, t, w): return np.array([np.nanmean(COLS[w][i] > t) if len(COLS[w][i]) else 0.0 for i in idx])
def macro(p, idx): return pd.Series(np.abs(p - D.y.values[idx])).groupby(G[idx]).mean().mean()
def fit_b2f(idx):
    out = {}
    for name, ii in [('all', idx)] + [(f, idx[D.mhz.values[idx] == f]) for f in np.unique(D.mhz.values[idx])]:
        out[name] = min(((macro(b2p(COLS0, ii, t, w), ii), t, w) for w in WIN for t in TAUS), key=lambda x: x[0])[1:]
    return out
def pred_b2f(par, COLS, idx):
    return np.array([np.nanmean(COLS[par.get(D.mhz.values[i], par['all'])[1]][i] > par.get(D.mhz.values[i], par['all'])[0]) if len(COLS[par.get(D.mhz.values[i], par['all'])[1]][i]) else 0.0 for i in idx])
def sub(idx, seed, cap):
    rng = np.random.default_rng(seed); return np.concatenate([rng.choice(idx[G[idx] == g], min((G[idx] == g).sum(), cap), replace=False) for g in np.unique(G[idx])])
def gbm(seed): return HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=50, l2_regularization=1.0, random_state=seed)

# ---- bed picking ----
A_s = uniform_filter1d(np.nan_to_num(AMP, nan=np.nanmin(AMP)), 4, axis=1); GRAD = np.zeros_like(A_s); GRAD[:, 2:-2] = A_s[:, 4:] - A_s[:, :-4]
S_f = np.nan_to_num(SC, nan=np.nanmin(SC)); A_f = np.nan_to_num(AMP, nan=np.nanmin(AMP))
Ap = np.pad(A_f, ((0, 0), (10, 10)), mode='edge'); Sp = np.pad(S_f, ((0, 0), (10, 10)), mode='edge')
WA = swv(Ap, 21, axis=1)[:, :, ::2]; WS = swv(Sp, 21, axis=1)[:, :, ::2]          # (N, 640, 11)
AMEAN = A_f.mean(1, keepdims=True); ASTD = A_f.std(1, keepdims=True) + 1e-6
def cellfeat(i, zs):
    return np.column_stack([WA[i, zs], WS[i, zs], GRAD[i, zs], (A_f[i, zs] - AMEAN[i]) / ASTD[i], zs * 0.5, np.full(len(zs), D.mhz.values[i]),
                            np.full(len(zs), D.maxd.values[i])])
def smooth_along(idx, h):
    out = h.copy(); d = D.iloc[idx]
    for k in np.unique(d.key):
        m = np.where(d.key.values == k)[0]; o = m[np.argsort(d.dist.values[m])]; out[o] = median_filter(h[o], size=21, mode='nearest')
    return out
def zmax(i): return int(min(NG - 1, D.maxd.values[i] / 0.5 - 1))
def bed_heur(idx):
    h = np.array([(20 + np.argmax(GRAD[i, 20:zmax(i)])) * 0.5 for i in idx]); return smooth_along(idx, h)
def bed_gbm(tr, te, seed):
    rng = np.random.default_rng(seed); X, Y = [], []
    for i in sub(tr, seed, 1000):
        zb = int(round(D.H.values[i] / 0.5)); zm = zmax(i)
        pos = np.arange(max(20, zb - 2), min(zm, zb + 3)); far = rng.integers(20, zm, 20)
        near = np.clip(zb + rng.choice([-1, 1], 5) * rng.integers(6, 30, 5), 20, zm - 1)
        zs = np.concatenate([pos, far, near]); X.append(cellfeat(i, zs)); Y.append((np.abs(zs - zb) <= 2).astype(int))
    clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, l2_regularization=1.0, random_state=seed).fit(np.vstack(X), np.concatenate(Y))
    h = np.zeros(len(te)); CH = 300
    for c0 in range(0, len(te), CH):
        ii = te[c0:c0 + CH]; Xs, owner, zz = [], [], []
        for j, i in enumerate(ii):
            zs = np.arange(20, zmax(i), 2); Xs.append(cellfeat(i, zs)); owner.append(np.full(len(zs), j)); zz.append(zs)
        p = clf.predict_proba(np.vstack(Xs))[:, 1]; owner = np.concatenate(owner); zz = np.concatenate(zz)
        best = pd.DataFrame({'o': owner, 'p': p, 'z': zz}).sort_values('p').groupby('o').z.last()
        h[c0:c0 + len(ii)] = best.reindex(range(len(ii))).values * 0.5
    return smooth_along(te, h)

R = {}; allidx = np.arange(N)
for seed in SEEDS:
    out = {}
    if 'P1' in PART:
        Hh = np.zeros(N); Hg = np.zeros(N)
        for g in np.unique(G):
            te = allidx[G == g]; tr = allidx[G != g]; Hh[te] = bed_heur(te); Hg[te] = bed_gbm(tr, te, seed); print('seed', seed, 'bed', g, flush=True)
        for nm, Hp in (('Bb0', Hh), ('Bb1', Hg)):
            e = pd.Series(np.abs(Hp - D.H.values)).groupby(G)
            out[f'bed_{nm}'] = dict(mae_m=float(e.mean().mean()), med_m=float(e.median().median()), within5=float(pd.Series(np.abs(Hp - D.H.values) <= 5).groupby(G).mean().mean()))
        best = min(('Bb0', 'Bb1'), key=lambda k: out[f'bed_{k}']['mae_m']); Hp = Hh if best == 'Bb0' else Hg; out['bed_best'] = best
        Fp, COLSp = build(np.clip(Hp, 15, None)); PM = np.zeros(N); PB = np.zeros(N); PMo = np.zeros(N)
        for g in np.unique(G):
            te = allidx[G == g]; tr = allidx[G != g]; ts = sub(tr, seed, 2000)
            m = gbm(seed).fit(F0[ts], D.y.values[ts]); PM[te] = np.clip(m.predict(Fp[te]), 0, 1); PMo[te] = np.clip(m.predict(F0[te]), 0, 1)
            PB[te] = pred_b2f(fit_b2f(sub(tr, seed, 400)), COLSp, te); print('seed', seed, 'e2e', g, flush=True)
        per = pd.DataFrame({'M': np.abs(PM - D.y.values), 'B2f': np.abs(PB - D.y.values), 'M_oracle': np.abs(PMo - D.y.values), 'g': G}).groupby('g').mean()
        rng = np.random.default_rng(seed); gl = per.index.values; dd = []
        for _ in range(1000):
            s = rng.choice(gl, len(gl)); dd.append(per.loc[s, 'M'].mean() - per.loc[s, 'B2f'].mean())
        out['e2e'] = dict(mae=per.mean().to_dict(), rel=float(per.M.mean() / per.B2f.mean()), d_ci=[float(np.quantile(dd, .025)), float(np.quantile(dd, .975))])
        pd.DataFrame({'glacier': G, 'H': D.H, 'Hh': Hh, 'Hg': Hg, 'y': D.y, 'PM': PM, 'PB': PB, 'PMo': PMo}).to_parquet(f'{RUN}/phase3_P1_seed{seed}.parquet')
    if 'P2' in PART:
        Fz = F0.copy()
        for f in np.unique(D.mhz.values):
            m = D.mhz.values == f; mu = np.nanmean(F0[m, 2:], 0); sd = np.nanstd(F0[m, 2:], 0) + 1e-6; Fz[m, 2:] = (F0[m, 2:] - mu) / sd
        f25 = D.mhz.values == 25; P = np.zeros(N)
        for g in np.unique(G):
            te = allidx[G == g]; tr = allidx[G != g]; ts = sub(tr, seed, 2000); P[te] = np.clip(gbm(seed).fit(Fz[ts], D.y.values[ts]).predict(Fz[te]), 0, 1)
        out['P2_lgo_mae'] = float(macro(P, allidx))
        for nm, tr, te in (('25->50/100', allidx[f25], allidx[~f25]), ('50/100->25', allidx[~f25], allidx[f25])):
            ts = sub(tr, seed, 2000); p = np.clip(gbm(seed).fit(Fz[ts], D.y.values[ts]).predict(Fz[te]), 0, 1); out[f'P2_{nm}'] = float(macro(p, te))
    R[seed] = out; print('RESULT', seed, json.dumps(out), flush=True)
    json.dump(R, open(f'{RUN}/phase3_results_{PART}.json', 'w'), indent=1)
