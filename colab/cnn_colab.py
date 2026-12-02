"""GPRX Phase 4A (PREREG_v3_phase4.txt, sha256 faa5dfe5...): CNN2D vs GBM, leave-glacier-out. Runs in Colab (GPU).
Data are fetched from Zenodo into Colab's temporary disk only (/content); nothing goes to the user's computer or Drive.
Usage in Colab: run convert step once (STEP='convert'), then STEP='train' with SEED in {0,1,2}."""
import os, sys, glob, json, subprocess, time, numpy as np, pandas as pd
STEP = globals().get('STEP', 'convert'); SEED = int(globals().get('SEED', 0))
W = '/content/gprx'; os.makedirs(W, exist_ok=True)
if STEP == 'convert':
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'remotezip', 'netCDF4', 'h5netcdf'], check=True)
    import urllib.request
    urllib.request.urlretrieve('https://zenodo.org/records/23101577/files/thickness_cts_points.arrow?download=1', f'{W}/thickness_cts_points.arrow')
    # convert.py (identical logic to the container version; paths adapted)
    src = open(f'{W}/convert.py').read() if os.path.exists(f'{W}/convert.py') else None
    assert src, 'upload convert.py first'
    gl = ['amenfonna', 'antoniabreen', 'austfonna', 'bergmesterbreen', 'dronbreen', 'edvardbreen', 'elfenbeinbreen', 'etonbreen', 'filantropbreen',
          'fimbulisen', 'finsterwalderbreen', 'jinnbreen', 'kroppbreen', 'lofthusbreen', 'moysalbreen', 'ragna_mariebreen', 'rugaasfonna',
          'scott_turnerbreen', 'slakbreen', 'svellnosbreen', 'vallakrabreen', 'von_postbreen', 'winsnesbreen']
    procs = [subprocess.Popen([sys.executable, f'{W}/convert.py'] + gl[i::4]) for i in range(4)]
    [p.wait() for p in procs]; print('npz', len(glob.glob(f'{W}/compact/*.npz')))
if STEP == 'train':
    import torch, torch.nn as nn, pyarrow.feather as pf
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'; print('device', dev, torch.cuda.get_device_name(0) if dev == 'cuda' else '')
    L = pf.read_table(f'{W}/thickness_cts_points.arrow').to_pandas(); NR, K = 128, 8; X, S, META = [], [], []
    for f in sorted(glob.glob(f'{W}/compact/*.npz')):
        key = os.path.basename(f)[:-4]; z = np.load(f); lab = L[L.radar_key == key].reset_index(drop=True)
        amp = z['amp'].astype(np.float32); sc = z['scat'].astype(np.float32); mhz = float(str(z['antenna']).split(' ')[0])
        order = np.argsort(lab.distance.values); keep = []
        for i in order:
            H = lab.thickness[i]
            if not np.isfinite(H) or H < 15 or not np.isfinite(lab.temperate_frac[i]) or np.isnan(sc[i, :int(H / 0.5)]).mean() > 0.2: continue
            keep.append(i)
        cols = []
        for i in keep:
            hb = int(lab.thickness[i] / 0.5); top = int(0.1 * hb); s = sc[i, :hb]; a = amp[i, :hb]
            sn = s - np.nanmedian(s[top:max(top + 4, int(0.35 * hb))]); zz = np.linspace(0, hb - 1, NR)
            cols.append(np.stack([np.interp(zz, np.arange(hb), np.nan_to_num(sn, nan=np.nanmedian(sn))), np.interp(zz, np.arange(hb), np.nan_to_num(a, nan=np.nanmedian(a)))]))
        cols = np.array(cols, np.float32)
        for j, i in enumerate(keep):
            idx = np.clip(np.arange(j - K, j + K + 1), 0, len(keep) - 1); X.append(cols[idx].transpose(1, 2, 0))   # (2, NR, 17)
            S.append([lab.thickness[i], mhz]); META.append((key.split('-')[0], mhz, float(lab.temperate_frac[i])))
    X = np.array(X, np.float32); S = np.array(S, np.float32); M = pd.DataFrame(META, columns=['g', 'mhz', 'y']); G = M.g.values; y = M.y.values.astype(np.float32)
    for f in np.unique(M.mhz):                                    # per-frequency standardisation (labels unused)
        m = M.mhz.values == f
        for c in range(2): mu, sd = X[m, c].mean(), X[m, c].std() + 1e-6; X[m, c] = (X[m, c] - mu) / sd
    S[:, 0] = S[:, 0] / 100.0; S[:, 1] = S[:, 1] / 100.0
    print('traces', len(X), 'glaciers', len(np.unique(G)), flush=True)
    class Net(nn.Module):
        def __init__(s):
            super().__init__(); ch = [2, 32, 64, 128, 128]; L_ = []
            for a, b in zip(ch[:-1], ch[1:]): L_ += [nn.Conv2d(a, b, 3, padding=1), nn.BatchNorm2d(b), nn.ReLU(), nn.MaxPool2d((2, 1))]
            s.f = nn.Sequential(*L_); s.h = nn.Sequential(nn.Linear(128 + 2, 64), nn.ReLU(), nn.Linear(64, 1))
        def forward(s, x, sc): return torch.sigmoid(s.h(torch.cat([s.f(x).mean((2, 3)), sc], 1))).squeeze(1)
    P = np.zeros(len(X)); t0 = time.time(); rng = np.random.default_rng(SEED)
    for g in np.unique(G):
        torch.manual_seed(SEED); te = np.where(G == g)[0]; tr = np.where(G != g)[0]
        net = Net().to(dev); opt = torch.optim.AdamW(net.parameters(), 1e-3)
        for ep in range(15):
            ii = np.concatenate([rng.choice(tr[G[tr] == h], min((G[tr] == h).sum(), 2000), replace=False) for h in np.unique(G[tr])]); rng.shuffle(ii); net.train()
            for b in range(0, len(ii), 256):
                bb = ii[b:b + 256]; xb = torch.from_numpy(X[bb]).to(dev); sb = torch.from_numpy(S[bb]).to(dev); yb = torch.from_numpy(y[bb]).to(dev)
                loss = (net(xb, sb) - yb).abs().mean(); opt.zero_grad(); loss.backward(); opt.step()
        net.eval(); out = []
        with torch.no_grad():
            for b in range(0, len(te), 2048):
                bb = te[b:b + 2048]; out.append(net(torch.from_numpy(X[bb]).to(dev), torch.from_numpy(S[bb]).to(dev)).cpu().numpy())
        P[te] = np.concatenate(out); print('seed', SEED, g, round(float(np.abs(P[te] - y[te]).mean()), 4), round(time.time() - t0), 's', flush=True)
    per = pd.Series(np.abs(P - y)).groupby(G).mean()
    res = dict(seed=SEED, cnn_macro_mae=float(per.mean()), per_glacier=per.round(4).to_dict(), minutes=round((time.time() - t0) / 60, 1))
    json.dump(res, open(f'{W}/cnn_seed{SEED}.json', 'w')); np.save(f'{W}/cnn_pred_seed{SEED}.npy', P)
    print('CNNRESULT', json.dumps(res))
