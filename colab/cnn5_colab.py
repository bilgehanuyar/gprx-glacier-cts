"""GPRX Phase 5 (PREREG_v4_phase5.txt): CNN2D robustness in Colab. MODE in {'lgo','xfreq','e2e'}; prints PHASE5RESULT JSON.
CNN2D architecture/training identical to cnn_colab.py (frozen)."""
import os, glob, json, time, numpy as np, pandas as pd, torch, torch.nn as nn, pyarrow.feather as pf
from sklearn.metrics import roc_auc_score
from scipy.stats import spearmanr
MODE = globals().get('MODE', 'lgo'); SEED = int(globals().get('SEED', 0)); W = '/content/gprx'
dev = 'cuda' if torch.cuda.is_available() else 'cpu'; print('device', dev, torch.cuda.get_device_name(0) if dev == 'cuda' else '', flush=True)
L = pf.read_table(f'{W}/thickness_cts_points.arrow').to_pandas(); NR, K = 128, 8
BED = None
if MODE == 'e2e':
    b = pd.read_parquet(f'{W}/bed_seed0.parquet'); BED = {(k, round(float(d), 3)): h for k, d, h in zip(b.key, b.dist, b.Hg)}

def build(use_pred):
    X, S, META = [], [], []
    for f in sorted(glob.glob(f'{W}/compact/*.npz')):
        key = os.path.basename(f)[:-4]; z = np.load(f); lab = L[L.radar_key == key].reset_index(drop=True)
        amp = z['amp'].astype(np.float32); sc = z['scat'].astype(np.float32); mhz = float(str(z['antenna']).split(' ')[0])
        keep = [i for i in np.argsort(lab.distance.values) if np.isfinite(lab.thickness[i]) and lab.thickness[i] >= 15 and np.isfinite(lab.temperate_frac[i])
                and np.isnan(sc[i, :int(lab.thickness[i] / 0.5)]).mean() <= 0.2]
        cols, Hs = [], []
        for i in keep:
            H = lab.thickness[i]
            if use_pred: H = float(np.clip(BED[(key, round(float(lab.distance[i]), 3))], 15, 319))
            hb = min(max(int(H / 0.5), 30), 640); top = int(0.1 * hb); s = sc[i, :hb]; a = amp[i, :hb]
            sn = s - np.nanmedian(s[top:max(top + 4, int(0.35 * hb))]); zz = np.linspace(0, hb - 1, NR)
            cols.append(np.stack([np.interp(zz, np.arange(hb), np.nan_to_num(sn, nan=np.nanmedian(sn))), np.interp(zz, np.arange(hb), np.nan_to_num(a, nan=np.nanmedian(a)))])); Hs.append(H)
        cols = np.array(cols, np.float32)
        for j, i in enumerate(keep):
            idx = np.clip(np.arange(j - K, j + K + 1), 0, len(keep) - 1); X.append(cols[idx].transpose(1, 2, 0)); S.append([Hs[j], mhz])
            r = lab.iloc[i]; META.append((key.split('-')[0], mhz, float(r.temperate_frac), float(r.thickness), float(r.temperate_user_nmad),
                                          float(r.temperate_lower), float(r.temperate_upper)))
    X = np.array(X, np.float32); S = np.array(S, np.float32); M = pd.DataFrame(META, columns=['g', 'mhz', 'y', 'H', 'nmad', 'lo', 'hi'])
    for f in np.unique(M.mhz):
        m = M.mhz.values == f
        for c in range(2): mu, sd = X[m, c].mean(), X[m, c].std() + 1e-6; X[m, c] = (X[m, c] - mu) / sd
    S = S / 100.0
    return X, S, M

class Net(nn.Module):
    def __init__(s):
        super().__init__(); ch = [2, 32, 64, 128, 128]; L_ = []
        for a, b in zip(ch[:-1], ch[1:]): L_ += [nn.Conv2d(a, b, 3, padding=1), nn.BatchNorm2d(b), nn.ReLU(), nn.MaxPool2d((2, 1))]
        s.f = nn.Sequential(*L_); s.h = nn.Sequential(nn.Linear(128 + 2, 64), nn.ReLU(), nn.Linear(64, 1))
    def forward(s, x, sc): return torch.sigmoid(s.h(torch.cat([s.f(x).mean((2, 3)), sc], 1))).squeeze(1)

def train_predict(X, S, y, G, tr, te, Xte=None, Ste=None, rng=None):
    torch.manual_seed(SEED); net = Net().to(dev); opt = torch.optim.AdamW(net.parameters(), 1e-3)
    for ep in range(15):
        ii = np.concatenate([rng.choice(tr[G[tr] == h], min((G[tr] == h).sum(), 2000), replace=False) for h in np.unique(G[tr])]); rng.shuffle(ii); net.train()
        for b in range(0, len(ii), 256):
            bb = ii[b:b + 256]; loss = (net(torch.from_numpy(X[bb]).to(dev), torch.from_numpy(S[bb]).to(dev)) - torch.from_numpy(y[bb]).to(dev)).abs().mean()
            opt.zero_grad(); loss.backward(); opt.step()
    Xt, St = (X, S) if Xte is None else (Xte, Ste); net.eval(); out = []
    with torch.no_grad():
        for b in range(0, len(te), 2048):
            bb = te[b:b + 2048]; out.append(net(torch.from_numpy(Xt[bb]).to(dev), torch.from_numpy(St[bb]).to(dev)).cpu().numpy())
    return np.concatenate(out)

def metrics(P, M, idx):
    d = M.iloc[idx].copy(); d['p'] = P[idx]; d['e'] = (d.p - d.y).abs(); d['ecm'] = d.e * d.H; d['hum'] = d.nmad
    per = d.groupby('g'); res = dict(macro_mae=float(per.e.mean().mean()))
    a = [roc_auc_score(g.y >= 0.05, g.p) for _, g in per if (g.y >= 0.05).nunique() == 2]; res['macro_auroc'] = float(np.mean(a)); res['n_auroc_glaciers'] = len(a)
    res['cts_err_m'] = float(per.ecm.median().mean()); res['human_nmad_m'] = float(per.hum.median().mean())
    res['within_consensus_iqr'] = float(np.mean(d.e <= (d.hi - d.lo) / 2 / d.H)); gm = per[['y', 'p']].mean(); res['glacier_spearman'] = float(spearmanr(gm.y, gm.p).correlation)
    t = d[d.y >= 0.05]; pt = t.groupby('g'); ok = pt.size()[pt.size() >= 50].index
    res['temp_cts_err_m'] = float(pt.ecm.median().loc[ok].mean()); res['temp_human_nmad_m'] = float(pt.hum.median().loc[ok].mean()); res['temp_n_glaciers'] = int(len(ok))
    res['temp_trace_mean_err_m'] = float(t.ecm.mean()); res['temp_trace_mean_human_m'] = float(t.hum.mean()); res['all_trace_mean_err_m'] = float(d.ecm.mean())
    res['per_glacier_mae'] = per.e.mean().round(4).to_dict(); return res

t0 = time.time(); rng = np.random.default_rng(SEED)
X, S, M = build(False); G = M.g.values; y = M.y.values.astype(np.float32); allidx = np.arange(len(X)); print('traces', len(X), flush=True)
if MODE in ('lgo', 'e2e'):
    if MODE == 'e2e': Xp, Sp, Mp = build(True); assert len(Xp) == len(X)
    P = np.zeros(len(X))
    for g in np.unique(G):
        te = allidx[G == g]; tr = allidx[G != g]
        P[te] = train_predict(X, S, y, G, tr, te, *((Xp, Sp) if MODE == 'e2e' else (None, None)), rng=rng)
        print(MODE, 'seed', SEED, g, round(float(np.abs(P[te] - y[te]).mean()), 4), round(time.time() - t0), 's', flush=True)
    res = metrics(P, M, allidx); np.save(f'{W}/p5_{MODE}_seed{SEED}.npy', P)
else:
    f25 = M.mhz.values == 25; res = {}
    for nm, tr, te in (('25->50/100', allidx[f25], allidx[~f25]), ('50/100->25', allidx[~f25], allidx[f25])):
        P = np.zeros(len(X)); P[te] = train_predict(X, S, y, G, tr, te, rng=rng); r = metrics(P, M, te); res[nm] = {k: v for k, v in r.items() if k != 'per_glacier_mae'}
        print(nm, json.dumps(res[nm]), flush=True)
res.update(mode=MODE, seed=SEED, minutes=round((time.time() - t0) / 60, 1))
json.dump(res, open(f'{W}/p5_{MODE}_seed{SEED}.json', 'w')); print('PHASE5RESULT', json.dumps(res), flush=True)
