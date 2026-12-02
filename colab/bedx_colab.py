"""Recompute the Phase 3 GBM bed picker (Bb1, seed 0, leave-glacier-out) in Colab with the identical phase3_gpr.py code and
export per-trace predicted thickness for CNN2D end-to-end (PREREG_v4 A3)."""
import sys, numpy as np, pandas as pd
src = open('/content/gprx/phase3_gpr.py').read()
src = src.replace('/home/claude/data/svalgpr/compact/', '/content/gprx/compact/').replace('/home/claude/data/svalgpr/dl/thickness_cts_points.arrow', '/content/gprx/thickness_cts_points.arrow')
src = src.replace("SEEDS = [int(s) for s in sys.argv[2].split(',')]", "SEEDS = []")
sys.argv = ['x', '/content/gprx', '', 'none']; exec(src)
Hg = np.zeros(N); allidx = np.arange(N)
for g in np.unique(G):
    te = allidx[G == g]; tr = allidx[G != g]; Hg[te] = bed_gbm(tr, te, 0); print('bed', g, round(float(np.abs(Hg[te] - D.H.values[te]).mean()), 2), flush=True)
pd.DataFrame({'key': D.key, 'dist': D.dist, 'H': D.H, 'Hg': Hg}).to_parquet('/content/gprx/bed_seed0.parquet')
e = pd.Series(np.abs(Hg - D.H.values)).groupby(G)
print('BEDRESULT', dict(mae=float(e.mean().mean()), med=float(e.median().median())), flush=True)
