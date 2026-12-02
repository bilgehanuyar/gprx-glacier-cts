"""GPRX v6 (PREREG_v6_audit.txt): CNN2D (architecture/training frozen as in cnn_colab.py) with
 - leakage-safe normalization: NORM in {'I' (inductive, training-glacier stats per fold), 'T' (per-glacier self-normalization, label-free)}
 - label-independent neighbour eligibility (all consensus points with finite thickness and valid radar)
 - MODE in {'lgo','xfreq','e2e'}; K = lateral half-width (8 = 17-trace patch; 0 = single trace)
Prints RESULT6 JSON and PRED6 lines (float16+zlib+base64 per-trace predictions) so results persist in the notebook."""
import os, glob, json, time, base64, zlib, numpy as np, pandas as pd, torch, torch.nn as nn, pyarrow.feather as pf
from sklearn.metrics import roc_auc_score
from scipy.stats import spearmanr
MODE = globals().get('MODE', 'lgo'); SEED = int(globals().get('SEED', 0)); NORM = globals().get('NORM', 'I'); K = int(globals().get('K', 8))
W = '/content/gprx'; NR = 128; TAG = f'{MODE}_N{NORM}_K{K}_s{SEED}'
dev = 'cuda' if torch.cuda.is_available() else 'cpu'; print('device', dev, TAG, flush=True)
L = pf.read_table(f'{W}/thickness_cts_points.arrow').to_pandas()
BED = pd.read_parquet(f'{W}/bed_seed0.parquet') if MODE == 'e2e' else None

def build(use_pred):
    COLS, TGT, NB, META = [], [], [], []
    for f in sorted(glob.glob(f'{W}/compact/*.npz')):
        key = os.path.basename(f)[:-4]; z = np.load(f); lab = L[L.radar_key == key].reset_index(drop=True)
        amp = z['amp'].astype(np.float32); sc = z['scat'].astype(np.float32); mhz = float(str(z['antenna']).split(' ')[0])
        order = np.argsort(lab.distance.values)
        if use_pred:
            b = BED[BED.key == key].sort_values('dist'); Hp = np.interp(lab.distance.values, b.dist.values, b.Hg.values)
        elig = []
        for i in order:   # neighbour eligibility: label-independent (finite thickness, valid radar)
            H = float(Hp[i]) if use_pred else lab.thickness[i]
            if not np.isfinite(H) or H <= 0: continue
            hb = min(max(int(H / 0.5), 30), 640)
            if np.isnan(sc[i, :hb]).mean() > 0.2: continue
            elig.append((i, hb))
        base = len(COLS); pos = {}
        for j, (i, hb) in enumerate(elig):
            top = int(0.1 * hb); s = sc[i, :hb]; a = amp[i, :hb]; sn = s - np.nanmedian(s[top:max(top + 4, int(0.35 * hb))]); zz = np.linspace(0, hb - 1, NR)
            COLS.append(np.stack([np.interp(zz, np.arange(hb), np.nan_to_num(sn, nan=np.nanmedian(sn))), np.interp(zz, np.arange(hb), np.nan_to_num(a, nan=np.nanmedian(a)))]).astype(np.float32))
            pos[i] = j
        n = len(elig)
        for i in order:   # targets: identical filter to all earlier experiments (uses consensus labels only to define the evaluation set)
            H = lab.thickness[i]
            if not np.isfinite(H) or H < 15 or not np.isfinite(lab.temperate_frac[i]) or np.isnan(sc[i, :int(H / 0.5)]).mean() > 0.2: continue
            if i not in pos: continue
            j = pos[i]; NB.append(base + np.clip(np.arange(j - K, j + K + 1), 0, n - 1))
            r = lab.iloc[i]; Hin = float(np.clip(Hp[i], 15, 319)) if use_pred else float(H)
            META.append((key.split('-')[0], mhz, float(r.temperate_frac), float(H), Hin, float(r.temperate_user_nmad)))
    M = pd.DataFrame(META, columns=['g', 'mhz', 'y', 'H', 'Hin', 'nmad'])
    return np.array(COLS, np.float32), np.array(NB, np.int64), M

def stats(C, NBc, idx):
    v = C[NBc[idx]]            # centre columns (n, 2, NR)
    return v.mean((0, 2)), v.std((0, 2)) + 1e-6

def norm_tables(C, NB, M, tr):
    """per-trace (mu, sd) arrays, shape (n, 2), for protocol NORM given training indices tr"""
    NBc = NB[:, K]; n = len(M); MU = np.zeros((n, 2), np.float32); SD = np.ones((n, 2), np.float32)
    if NORM == 'T':
        for g in np.unique(M.g):
            m = np.where(M.g.values == g)[0]; mu, sd = stats(C, NBc, m); MU[m] = mu; SD[m] = sd
    else:
        pooled = stats(C, NBc, tr)
        for f in np.unique(M.mhz):
            m = np.where(M.mhz.values == f)[0]; trf = tr[M.mhz.values[tr] == f]
            mu, sd = stats(C, NBc, trf) if len(trf) else pooled; MU[m] = mu; SD[m] = sd
    return MU, SD

class Net(nn.Module):
    def __init__(s):
        super().__init__(); ch = [2, 32, 64, 128, 128]; L_ = []
        for a, b in zip(ch[:-1], ch[1:]): L_ += [nn.Conv2d(a, b, 3, padding=1), nn.BatchNorm2d(b), nn.ReLU(), nn.MaxPool2d((2, 1))]
        s.f = nn.Sequential(*L_); s.h = nn.Sequential(nn.Linear(128 + 2, 64), nn.ReLU(), nn.Linear(64, 1))
    def forward(s, x, sc): return torch.sigmoid(s.h(torch.cat([s.f(x).mean((2, 3)), sc], 1))).squeeze(1)

def batch(C, NB, M, MU, SD, bb, use_in):
    x = C[NB[bb]].transpose(0, 2, 3, 1)                                   # (B, 2, NR, 2K+1)
    x = (x - MU[bb][:, :, None, None]) / SD[bb][:, :, None, None]
    Hc = (M.Hin.values if use_in else M.H.values)[bb]
    s = np.stack([Hc / 100.0, M.mhz.values[bb] / 100.0], 1).astype(np.float32)
    return torch.from_numpy(x.astype(np.float32)).to(dev), torch.from_numpy(s).to(dev)

def train_predict(Ctr, NBtr, Mtr, Cte, NBte, Mte, tr, te, rng, te_pred):
    MU, SD = norm_tables(Ctr, NBtr, Mtr, tr)
    if Cte is not Ctr: MUt, SDt = norm_tables(Cte, NBte, Mte, tr)
    else: MUt, SDt = MU, SD
    y = Mtr.y.values.astype(np.float32); G = Mtr.g.values
    torch.manual_seed(SEED); net = Net().to(dev); opt = torch.optim.AdamW(net.parameters(), 1e-3)
    for ep in range(15):
        ii = np.concatenate([rng.choice(tr[G[tr] == h], min((G[tr] == h).sum(), 2000), replace=False) for h in np.unique(G[tr])]); rng.shuffle(ii); net.train()
        for b in range(0, len(ii), 256):
            bb = ii[b:b + 256]; xb, sb = batch(Ctr, NBtr, Mtr, MU, SD, bb, False)
            loss = (net(xb, sb) - torch.from_numpy(y[bb]).to(dev)).abs().mean(); opt.zero_grad(); loss.backward(); opt.step()
    net.eval(); out = []
    with torch.no_grad():
        for b in range(0, len(te), 2048):
            bb = te[b:b + 2048]; xb, sb = batch(Cte, NBte, Mte, MUt, SDt, bb, te_pred); out.append(net(xb, sb).cpu().numpy())
    return np.concatenate(out)

def metrics(P, M, idx):
    d = M.iloc[idx].copy(); d['p'] = P[idx]; d['e'] = (d.p - d.y).abs(); d['ecm'] = d.e * d.H
    per = d.groupby('g'); res = dict(macro_mae=float(per.e.mean().mean()))
    a = [roc_auc_score(g.y >= 0.05, g.p) for _, g in per if (g.y >= 0.05).nunique() == 2]; res['macro_auroc'] = float(np.mean(a)); res['n_auroc_glaciers'] = len(a)
    res['cts_err_m'] = float(per.ecm.median().mean()); res['human_nmad_m'] = float(per.nmad.median().mean())
    t = d[d.y >= 0.05]; pt = t.groupby('g'); ok = pt.size()[pt.size() >= 50].index
    res['temp_cts_err_m'] = float(pt.ecm.median().loc[ok].mean()); res['temp_human_nmad_m'] = float(pt.nmad.median().loc[ok].mean())
    gm = per[['y', 'p']].mean(); res['glacier_spearman'] = float(spearmanr(gm.y, gm.p).correlation)
    res['per_glacier_mae'] = per.e.mean().round(4).to_dict(); return res

t0 = time.time(); rng = np.random.default_rng(SEED)
C, NB, M = build(False); G = M.g.values; allidx = np.arange(len(M)); print('targets', len(M), 'context traces', len(C), flush=True)
P = np.full(len(M), np.nan)
if MODE in ('lgo', 'e2e'):
    if MODE == 'e2e':
        Cp, NBp, Mp = build(True); assert len(Mp) == len(M) and (Mp.y.values == M.y.values).all()
    for g in np.unique(G):
        te = allidx[G == g]; tr = allidx[G != g]
        if MODE == 'e2e': P[te] = train_predict(C, NB, M, Cp, NBp, Mp, tr, te, rng, True)
        else: P[te] = train_predict(C, NB, M, C, NB, M, tr, te, rng, False)
        print(TAG, g, round(float(np.abs(P[te] - M.y.values[te]).mean()), 4), round(time.time() - t0), 's', flush=True)
    res = metrics(P, M, allidx)
else:
    gf = M.groupby('g').mhz.agg(lambda v: tuple(sorted(set(v)))); only25 = gf[gf == (25.0,)].index; only100 = gf[gf == (100.0,)].index
    a25 = allidx[M.g.isin(only25).values]; a100 = allidx[M.g.isin(only100).values]; res = {'n_glaciers_25': int(len(only25)), 'n_glaciers_100': int(len(only100))}
    for nm, tr, te in (('25->100', a25, a100), ('100->25', a100, a25)):  # glacier-disjoint (PREREG_v6 amendment 1)
        P[te] = train_predict(C, NB, M, C, NB, M, tr, te, rng, False); r = metrics(P, M, te); res[nm] = {k: v for k, v in r.items() if k != 'per_glacier_mae'}
        print(TAG, nm, json.dumps(res[nm]), flush=True)
res.update(tag=TAG, minutes=round((time.time() - t0) / 60, 1), n_targets=int(len(M)))
json.dump(res, open(f'{W}/r6_{TAG}.json', 'w')); np.save(f'{W}/p6_{TAG}.npy', P)
print('RESULT6', json.dumps(res), flush=True)
print('PRED6', TAG, base64.b64encode(zlib.compress(P.astype(np.float16).tobytes(), 9)).decode(), flush=True)
"""GPRX v6 (PREREG_v6_audit.txt): CNN2D (architecture/training frozen as in cnn_colab.py) with
 - leakage-safe normalization: NORM in {'I' (inductive, training-glacier stats per fold), 'T' (per-glacier self-normalization, label-free)}
 - label-independent neighbour eligibility (all consensus points with finite thickness and valid radar)
 - MODE in {'lgo','xfreq','e2e'}; K = lateral half-width (8 = 17-trace patch; 0 = single trace)
Prints RESULT6 JSON and PRED6 lines (float16+zlib+base64 per-trace predictions) so results persist in the notebook."""
import os, glob, json, time, base64, zlib, numpy as np, pandas as pd, torch, torch.nn as nn, pyarrow.feather as pf
from sklearn.metrics import roc_auc_score
from scipy.stats import spearmanr
MODE = globals().get('MODE', 'lgo'); SEED = int(globals().get('SEED', 0)); NORM = globals().get('NORM', 'I'); K = int(globals().get('K', 8))
W = '/content/gprx'; NR = 128; TAG = f'{MODE}_N{NORM}_K{K}_s{SEED}'
dev = 'cuda' if torch.cuda.is_available() else 'cpu'; print('device', dev, TAG, flush=True)
L = pf.read_table(f'{W}/thickness_cts_points.arrow').to_pandas()
BED = pd.read_parquet(f'{W}/bed_seed0.parquet') if MODE == 'e2e' else None

def build(use_pred):
    COLS, TGT, NB, META = [], [], [], []
    for f in sorted(glob.glob(f'{W}/compact/*.npz')):
        key = os.path.basename(f)[:-4]; z = np.load(f); lab = L[L.radar_key == key].reset_index(drop=True)
        amp = z['amp'].astype(np.float32); sc = z['scat'].astype(np.float32); mhz = float(str(z['antenna']).split(' ')[0])
        order = np.argsort(lab.distance.values)
        if use_pred:
            b = BED[BED.key == key].sort_values('dist'); Hp = np.interp(lab.distance.values, b.dist.values, b.Hg.values)
        elig = []
        for i in order:   # neighbour eligibility: label-independent (finite thickness, valid radar)
            H = float(Hp[i]) if use_pred else lab.thickness[i]
            if not np.isfinite(H) or H <= 0: continue
            hb = min(max(int(H / 0.5), 30), 640)
            if np.isnan(sc[i, :hb]).mean() > 0.2: continue
            elig.append((i, hb))
        base = len(COLS); pos = {}
        for j, (i, hb) in enumerate(elig):
            top = int(0.1 * hb); s = sc[i, :hb]; a = amp[i, :hb]; sn = s - np.nanmedian(s[top:max(top + 4, int(0.35 * hb))]); zz = np.linspace(0, hb - 1, NR)
            COLS.append(np.stack([np.interp(zz, np.arange(hb), np.nan_to_num(sn, nan=np.nanmedian(sn))), np.interp(zz, np.arange(hb), np.nan_to_num(a, nan=np.nanmedian(a)))]).astype(np.float32))
            pos[i] = j
        n = len(elig)
        for i in order:   # targets: identical filter to all earlier experiments (uses consensus labels only to define the evaluation set)
            H = lab.thickness[i]
            if not np.isfinite(H) or H < 15 or not np.isfinite(lab.temperate_frac[i]) or np.isnan(sc[i, :int(H / 0.5)]).mean() > 0.2: continue
            if i not in pos: continue
            j = pos[i]; NB.append(base + np.clip(np.arange(j - K, j + K + 1), 0, n - 1))
            r = lab.iloc[i]; Hin = float(np.clip(Hp[i], 15, 319)) if use_pred else float(H)
            META.append((key.split('-')[0], mhz, float(r.temperate_frac), float(H), Hin, float(r.temperate_user_nmad)))
    M = pd.DataFrame(META, columns=['g', 'mhz', 'y', 'H', 'Hin', 'nmad'])
    return np.array(COLS, np.float32), np.array(NB, np.int64), M

def stats(C, NBc, idx):
    v = C[NBc[idx]]            # centre columns (n, 2, NR)
    return v.mean((0, 2)), v.std((0, 2)) + 1e-6

def norm_tables(C, NB, M, tr):
    """per-trace (mu, sd) arrays, shape (n, 2), for protocol NORM given training indices tr"""
    NBc = NB[:, K]; n = len(M); MU = np.zeros((n, 2), np.float32); SD = np.ones((n, 2), np.float32)
    if NORM == 'T':
        for g in np.unique(M.g):
            m = np.where(M.g.values == g)[0]; mu, sd = stats(C, NBc, m); MU[m] = mu; SD[m] = sd
    else:
        pooled = stats(C, NBc, tr)
        for f in np.unique(M.mhz):
            m = np.where(M.mhz.values == f)[0]; trf = tr[M.mhz.values[tr] == f]
            mu, sd = stats(C, NBc, trf) if len(trf) else pooled; MU[m] = mu; SD[m] = sd
    return MU, SD

class Net(nn.Module):
    def __init__(s):
        super().__init__(); ch = [2, 32, 64, 128, 128]; L_ = []
        for a, b in zip(ch[:-1], ch[1:]): L_ += [nn.Conv2d(a, b, 3, padding=1), nn.BatchNorm2d(b), nn.ReLU(), nn.MaxPool2d((2, 1))]
        s.f = nn.Sequential(*L_); s.h = nn.Sequential(nn.Linear(128 + 2, 64), nn.ReLU(), nn.Linear(64, 1))
    def forward(s, x, sc): return torch.sigmoid(s.h(torch.cat([s.f(x).mean((2, 3)), sc], 1))).squeeze(1)

def batch(C, NB, M, MU, SD, bb, use_in):
    x = C[NB[bb]].transpose(0, 2, 3, 1)                                   # (B, 2, NR, 2K+1)
    x = (x - MU[bb][:, :, None, None]) / SD[bb][:, :, None, None]
    Hc = (M.Hin.values if use_in else M.H.values)[bb]
    s = np.stack([Hc / 100.0, M.mhz.values[bb] / 100.0], 1).astype(np.float32)
    return torch.from_numpy(x.astype(np.float32)).to(dev), torch.from_numpy(s).to(dev)

def train_predict(Ctr, NBtr, Mtr, Cte, NBte, Mte, tr, te, rng, te_pred):
    MU, SD = norm_tables(Ctr, NBtr, Mtr, tr)
    if Cte is not Ctr: MUt, SDt = norm_tables(Cte, NBte, Mte, tr)
    else: MUt, SDt = MU, SD
    y = Mtr.y.values.astype(np.float32); G = Mtr.g.values
    torch.manual_seed(SEED); net = Net().to(dev); opt = torch.optim.AdamW(net.parameters(), 1e-3)
    for ep in range(15):
        ii = np.concatenate([rng.choice(tr[G[tr] == h], min((G[tr] == h).sum(), 2000), replace=False) for h in np.unique(G[tr])]); rng.shuffle(ii); net.train()
        for b in range(0, len(ii), 256):
            bb = ii[b:b + 256]; xb, sb = batch(Ctr, NBtr, Mtr, MU, SD, bb, False)
            loss = (net(xb, sb) - torch.from_numpy(y[bb]).to(dev)).abs().mean(); opt.zero_grad(); loss.backward(); opt.step()
    net.eval(); out = []
    with torch.no_grad():
        for b in range(0, len(te), 2048):
            bb = te[b:b + 2048]; xb, sb = batch(Cte, NBte, Mte, MUt, SDt, bb, te_pred); out.append(net(xb, sb).cpu().numpy())
    return np.concatenate(out)

def metrics(P, M, idx):
    d = M.iloc[idx].copy(); d['p'] = P[idx]; d['e'] = (d.p - d.y).abs(); d['ecm'] = d.e * d.H
    per = d.groupby('g'); res = dict(macro_mae=float(per.e.mean().mean()))
    a = [roc_auc_score(g.y >= 0.05, g.p) for _, g in per if (g.y >= 0.05).nunique() == 2]; res['macro_auroc'] = float(np.mean(a)); res['n_auroc_glaciers'] = len(a)
    res['cts_err_m'] = float(per.ecm.median().mean()); res['human_nmad_m'] = float(per.nmad.median().mean())
    t = d[d.y >= 0.05]; pt = t.groupby('g'); ok = pt.size()[pt.size() >= 50].index
    res['temp_cts_err_m'] = float(pt.ecm.median().loc[ok].mean()); res['temp_human_nmad_m'] = float(pt.nmad.median().loc[ok].mean())
    gm = per[['y', 'p']].mean(); res['glacier_spearman'] = float(spearmanr(gm.y, gm.p).correlation)
    res['per_glacier_mae'] = per.e.mean().round(4).to_dict(); return res

t0 = time.time(); rng = np.random.default_rng(SEED)
C, NB, M = build(False); G = M.g.values; allidx = np.arange(len(M)); print('targets', len(M), 'context traces', len(C), flush=True)
P = np.full(len(M), np.nan)
if MODE in ('lgo', 'e2e'):
    if MODE == 'e2e':
        Cp, NBp, Mp = build(True); assert len(Mp) == len(M) and (Mp.y.values == M.y.values).all()
    for g in np.unique(G):
        te = allidx[G == g]; tr = allidx[G != g]
        if MODE == 'e2e': P[te] = train_predict(C, NB, M, Cp, NBp, Mp, tr, te, rng, True)
        else: P[te] = train_predict(C, NB, M, C, NB, M, tr, te, rng, False)
        print(TAG, g, round(float(np.abs(P[te] - M.y.values[te]).mean()), 4), round(time.time() - t0), 's', flush=True)
    res = metrics(P, M, allidx)
else:
    f25 = M.mhz.values == 25; res = {}
    for nm, tr, te in (('25->50/100', allidx[f25], allidx[~f25]), ('50/100->25', allidx[~f25], allidx[f25])):
        P[te] = train_predict(C, NB, M, C, NB, M, tr, te, rng, False); r = metrics(P, M, te); res[nm] = {k: v for k, v in r.items() if k != 'per_glacier_mae'}
        print(TAG, nm, json.dumps(res[nm]), flush=True)
res.update(tag=TAG, minutes=round((time.time() - t0) / 60, 1), n_targets=int(len(M)))
json.dump(res, open(f'{W}/r6_{TAG}.json', 'w')); np.save(f'{W}/p6_{TAG}.npy', P)
print('RESULT6', json.dumps(res), flush=True)
print('PRED6', TAG, base64.b64encode(zlib.compress(P.astype(np.float16).tobytes(), 9)).decode(), flush=True)
