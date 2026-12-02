"""GPRX Phase 4 B (external bed test, Scott Turnerbreen 2026) and C (two-stage model) — PREREG_v3_phase4.txt (sha256 faa5dfe5...)."""
import sys, json, numpy as np, pandas as pd, xarray as xr
from scipy.ndimage import median_filter, uniform_filter1d
from numpy.lib.stride_tricks import sliding_window_view as swv
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
RUN = sys.argv[1]; WHAT = sys.argv[2]
sys.argv = ['x', RUN, '', 'none']
exec(open('/home/claude/work/gpr/phase3_gpr.py').read().replace("SEEDS = [int(s) for s in sys.argv[2].split(',')]", "SEEDS = []"))
out = {}
if 'B' in WHAT:
    d = xr.open_dataset('/home/claude/data/scottt26/dl/scott-turnerbreen-gpr-2026-processed.nc')
    g = json.load(open('/home/claude/data/scottt26/dl/erik-picked-layer-points.geojson'))
    pk = pd.DataFrame([f['properties'] for f in g['features']]); pk = pk[pk.layer == 'bed']
    A = d.data.values.astype(np.float32); depth = d.depth.values; hp = A - median_filter(A, size=(1, 31), mode='nearest')
    xs = np.clip(np.round(pk.trace.values).astype(int), 0, A.shape[1] - 1); bins = np.digitize(depth, np.arange(0, 320, 0.5)) - 1
    amp = np.full((len(xs), NG), np.nan, np.float32); sc = amp.copy(); aA = np.abs(A[:, xs]); aH = np.abs(hp[:, xs])
    for b in range(NG):
        m = bins == b
        if m.any(): amp[:, b] = aA[m].mean(0); sc[:, b] = aH[m].mean(0)
    amp = np.log10(amp + 1e-6); sc = np.log10(sc + 1e-6); md = float(depth.max())
    # append external traces to the global arrays so the Phase 3 bed functions can be reused unchanged
    n0 = N; AMP = np.vstack([AMP, amp]); SC = np.vstack([SC, sc])
    ext = pd.DataFrame(dict(key='scottt26', glacier='scottt26_ext', dist=pk.distance_m.values, H=pk.depth_m.values, mhz=100.0, maxd=md, y=np.nan))
    D = pd.concat([D, ext], ignore_index=True); G = D.glacier.values; N = len(D)
    A_s = uniform_filter1d(np.nan_to_num(AMP, nan=np.nanmin(AMP)), 4, axis=1); GRAD = np.zeros_like(A_s); GRAD[:, 2:-2] = A_s[:, 4:] - A_s[:, :-4]
    S_f = np.nan_to_num(SC, nan=np.nanmin(SC)); A_f = np.nan_to_num(AMP, nan=np.nanmin(AMP))
    Ap = np.pad(A_f, ((0, 0), (10, 10)), mode='edge'); Sp = np.pad(S_f, ((0, 0), (10, 10)), mode='edge')
    WA = swv(Ap, 21, axis=1)[:, :, ::2]; WS = swv(Sp, 21, axis=1)[:, :, ::2]
    AMEAN = A_f.mean(1, keepdims=True); ASTD = A_f.std(1, keepdims=True) + 1e-6
    te = np.arange(n0, N); tr = np.arange(n0); res = {}
    for nm, h in (('Bb0', bed_heur(te)), ('Bb1', bed_gbm(tr, te, 0))):
        e = np.abs(h - D.H.values[te]); res[nm] = dict(mae_m=float(e.mean()), median_m=float(np.median(e)), within5=float((e <= 5).mean()), n=int(len(te)))
    out['B_external_bed_scottt26'] = res; print('B', json.dumps(res), flush=True)
if 'C' in WHAT:
    Fz = F0.copy()
    for f in np.unique(D.mhz.values):
        m = D.mhz.values == f; mu = np.nanmean(F0[m, 2:], 0); sd = np.nanstd(F0[m, 2:], 0) + 1e-6; Fz[m, 2:] = (F0[m, 2:] - mu) / sd
    allidx = np.arange(N); res = {}
    cold = pd.Series(D.y.values).groupby(G).mean(); cold = cold[cold < 0.05].index.values
    for seed in (0, 1, 2):
        P1, P2 = np.zeros(N), np.zeros(N)
        for g in np.unique(G):
            te = allidx[G == g]; tr = allidx[G != g]; ts = sub(tr, seed, 2000); y = D.y.values
            P1[te] = np.clip(gbm(seed).fit(Fz[ts], y[ts]).predict(Fz[te]), 0, 1)
            clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=50, l2_regularization=1.0, random_state=seed).fit(Fz[ts], (y[ts] >= 0.05).astype(int))
            tp = ts[y[ts] >= 0.05]; reg = gbm(seed).fit(Fz[tp], y[tp])
            P2[te] = clf.predict_proba(Fz[te])[:, 1] * np.clip(reg.predict(Fz[te]), 0, 1)
        mae = lambda p: float(pd.Series(np.abs(p - D.y.values)).groupby(G).mean().mean())
        cm = lambda p: float(pd.Series(p).groupby(G).mean().loc[cold].mean())
        res[seed] = dict(M_fz=mae(P1), M2s=mae(P2), cold_mean_M_fz=cm(P1), cold_mean_M2s=cm(P2), n_cold=int(len(cold)))
        print('C', seed, json.dumps(res[seed]), flush=True)
    out['C_two_stage'] = res
json.dump(out, open(f'{RUN}/phase4_{WHAT}.json', 'w'), indent=1)
