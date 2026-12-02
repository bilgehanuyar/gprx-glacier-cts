"""Fig 2 (v6): per-glacier LGO MAE, mean of seeds 0-2: B2f threshold (Gate 2), M2s and GBM-ctx (N_I, gbm6), CNN (N_I, cnn6)."""
import json, sys, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
OUT = sys.argv[1]; R = '/home/claude/runs/'
g2 = json.load(open(R + 'GPRX_run_20261126_v1/gate2_results.json')); gb = json.load(open(R + 'GPRX_v6/gbm6_results.json')); cn = json.load(open(R + 'GPRX_v6/cnn/cnn6_results.json'))
pg = lambda f: pd.DataFrame(f).mean(1)
B2f = pg({s: g2[s]['per_glacier']['B2f'] for s in '012'}) if isinstance(g2['0']['per_glacier'], dict) and 'B2f' in g2['0']['per_glacier'] else None
if B2f is None:
    B2f = pg({s: {g: v['B2f'] for g, v in g2[s]['per_glacier'].items()} for s in '012'})
T = pd.DataFrame({'B2f threshold': B2f, 'M2s (GBM)': pg({s: gb[s]['per_glacier']['M2s_I'] for s in '012'}),
                  'GBM-ctx': pg({s: gb[s]['per_glacier']['ctx_I'] for s in '012'}), 'CNN': pg({s: cn[f'lgo_NI_K8_s{s}']['per_glacier_mae'] for s in '012'})})
y = pd.read_parquet(R + 'GPRX_run_20261126_v1/gate2_preds_seed0.parquet').groupby('glacier').y.mean(); T['f'] = y; T = T.sort_values('f')
T.round(4).to_csv(OUT + '/fig2_per_glacier.csv')
fig, ax = plt.subplots(figsize=(7.2, 3.4), constrained_layout=True); x = np.arange(len(T))
for (c, col, m) in zip(['B2f threshold', 'M2s (GBM)', 'GBM-ctx', 'CNN'], ['#9e9e9e', '#edae49', '#1b6ca8', '#d1495b'], 'osD^'):
    ax.plot(x, T[c], m, color=col, ms=4.5, label=f'{c} (mean {T[c].mean():.3f})', mec='k', mew=0.3)
ax.set_xticks(x); ax.set_xticklabels([f'{g.replace("_", " ")} ({v:.2f})' for g, v in T.f.items()], rotation=60, ha='right', fontsize=6)
ax.set_ylabel('MAE of temperate fraction', fontsize=8); ax.tick_params(axis='y', labelsize=7); ax.grid(axis='y', lw=0.3)
ax.set_xlabel('Held-out glacier (glacier-mean consensus f)', fontsize=8); ax.legend(fontsize=6.5, ncol=2, frameon=False)
fig.savefig(OUT + '/Fig2_per_glacier_v6.png', dpi=300); fig.savefig(OUT + '/Fig2_per_glacier_v6.pdf'); print(T.mean().round(4))
