"""Stream processed radargrams (Mannerfelt et al. 2026, Zenodo 23101577) member-by-member via HTTP range requests and
store only compact per-trace depth profiles at the consensus-labelled traces (no full radargrams kept on disk).
Channels (depth grid 0-320 m, 0.5 m):
  amp  : log10(block-mean |A|)                        -- reflection strength
  scat : log10(block-mean |A - median_x(A, 31 traces)|) -- horizontally incoherent energy (englacial scattering proxy)
"""
import sys, io, os, json, numpy as np, pandas as pd, xarray as xr, pyarrow.feather as pf, warnings
from remotezip import RemoteZip
from scipy.ndimage import median_filter
warnings.filterwarnings('ignore')
OUT = '/home/claude/data/svalgpr/compact/'; os.makedirs(OUT, exist_ok=True)
URL = 'https://zenodo.org/records/23101577/files/radargrams-{}.zip?download=1'
L = pf.read_table('/home/claude/data/svalgpr/dl/thickness_cts_points.arrow').to_pandas()
L['glacier'] = L.radar_key.str.split('-').str[0]
GRID = np.arange(0, 320, 0.5)
glaciers = sys.argv[1:] or sorted(L.glacier.unique())
log = open(OUT + 'convert_log.txt', 'a')
for g in glaciers:
    try:
        z = RemoteZip(URL.format(g))
    except Exception as e:
        print(g, 'ERR open', e, file=log, flush=True); continue
    for info in z.infolist():
        if not info.filename.endswith('_processed.nc'): continue
        key = info.filename.split('/')[0]
        if os.path.exists(OUT + key + '.npz'): continue
        lab = L[L.radar_key == key]
        if lab.empty: print(key, 'no labels', file=log, flush=True); continue
        d = xr.open_dataset(io.BytesIO(z.read(info.filename)))
        A = d.data.values.astype(np.float32); depth = d.depth.values.astype(np.float32)
        hp = A - median_filter(A, size=(1, 31), mode='nearest')
        xs = np.clip(lab.x.values.astype(int), 0, A.shape[1] - 1)
        bins = np.digitize(depth, GRID) - 1
        amp = np.full((len(xs), len(GRID)), np.nan, np.float32); sc = amp.copy()
        absA = np.abs(A[:, xs]); absH = np.abs(hp[:, xs])
        for b in range(len(GRID)):
            m = bins == b
            if m.any(): amp[:, b] = absA[m].mean(0); sc[:, b] = absH[m].mean(0)
        np.savez_compressed(OUT + key + '.npz', amp=np.log10(amp + 1e-6).astype(np.float16), scat=np.log10(sc + 1e-6).astype(np.float16),
                            x=xs, antenna=str(d.attrs.get('antenna', '')), vel=float(d.attrs.get('medium_velocity', 0.168)),
                            maxdepth=float(depth.max()))
        print(key, A.shape, d.attrs.get('antenna'), round(float(depth.max()), 1), file=log, flush=True)
        del A, hp, d
