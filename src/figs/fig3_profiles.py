"""Fig 3: example profiles. Scattering radargram (compact npz) with consensus CTS, interpreter spread (+-NMAD) and the
leave-one-glacier-out CNN prediction (N_I, K=8, seed 0; decoded from the notebook PRED6 output)."""
import sys, numpy as np, pandas as pd, pyarrow.feather as pf, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
D = sys.argv[1]; OUT = sys.argv[2]
L = pf.read_table('/home/claude/data/svalgpr/dl/thickness_cts_points.arrow').to_pandas()
fig, axs = plt.subplots(2, 1, figsize=(7.2, 6.0), constrained_layout=True)
for ax, key, tag in zip(axs, ['kroppbreen-20230228-DAT_0042_A1_1', 'slakbreen-20240310-DAT_0289_A1_1'], 'ab'):
    z = np.load(f'/home/claude/data/svalgpr/compact/{key}.npz'); lab = L[L.radar_key == key].reset_index(drop=True); sc = z['scat'].astype(float)
    order = np.argsort(lab.distance.values); tg = []
    for i in order:  # identical target filter to cnn6 build() (all target traces here are also eligible neighbours)
        H = lab.thickness[i]
        if not np.isfinite(H) or H < 15 or not np.isfinite(lab.temperate_frac[i]) or np.isnan(sc[i, :int(H / 0.5)]).mean() > 0.2: continue
        tg.append(i)
    P = pd.read_csv(f'{D}/{key.split("-")[0]}_pred_s0.csv'); assert len(P) == len(tg) and np.allclose(P.y, lab.temperate_frac[tg])
    d = lab.distance.values[order]; img = sc[order][:, :int(np.nanmax(lab.thickness) / 0.5) + 20].T
    img = img - np.nanmedian(img, 1, keepdims=True); step = np.median(np.diff(d)); gap = np.where(np.diff(d) > 5 * step)[0]
    dd = np.insert(d, gap + 1, d[gap] + step); img = np.insert(img, gap + 1, np.nan, axis=1)   # blank columns at data gaps
    ax.pcolormesh(dd, np.arange(img.shape[0]) * 0.5, img, cmap='Greys', shading='nearest', rasterized=True,
                  vmin=np.nanpercentile(img, 5), vmax=np.nanpercentile(img, 97))
    x = lab.distance.values[tg].astype(float); H = lab.thickness.values[tg].astype(float)
    br = np.where(np.diff(x) > 5 * step)[0] + 1   # break lines at gaps
    def nb(a): return np.insert(np.asarray(a, float), br, np.nan)
    P = pd.DataFrame({c: nb(P[c]) for c in P.columns}); x = nb(x); x[br + np.arange(len(br))] = x[br + np.arange(len(br)) - 1] + step; H = nb(H)
    ax.plot(x, H, color='#555555', lw=0.8, label='bed (consensus)')
    cts = H * (1 - P.y.values); ax.fill_between(x, np.clip(cts - P.nmad.values, 0, H), np.minimum(cts + P.nmad.values, H), color='#1b6ca8', alpha=0.25, lw=0, label='interpreter spread (±NMAD)')
    ax.plot(x, cts, color='#1b6ca8', lw=1.0, label='CTS, consensus')
    ax.plot(x, H * (1 - P.p.values), color='#d1495b', lw=1.0, ls='--', label='CTS, CNN (glacier unseen)')
    mae = np.nanmean(np.abs(P.p - P.y)); t = P.y.values >= 0.05; ecm = np.nanmedian((np.abs(P.p - P.y) * H)[t]); hn = np.nanmedian(P.nmad.values[t])
    ax.set_title(f'({tag}) {key.split("-")[0].capitalize()}, {key.split("-")[1][:4]}, {int(float(str(z["antenna"]).split()[0]))} MHz — MAE(f) {mae:.3f}, temperate traces: median |ΔCTS| {ecm:.1f} m vs interpreter NMAD {hn:.1f} m', fontsize=8, loc='left')
    ax.set_ylabel('Depth (m)', fontsize=8); ax.tick_params(labelsize=7); ax.set_ylim(np.nanmax(H) + 8, 0); ax.set_xlim(np.nanmin(x), np.nanmax(x))
axs[-1].set_xlabel('Distance along profile (m)', fontsize=8); axs[0].legend(fontsize=6.5, loc='lower right', framealpha=0.9)
fig.savefig(OUT + '/Fig3_example_profiles.png', dpi=300); fig.savefig(OUT + '/Fig3_example_profiles.pdf')
