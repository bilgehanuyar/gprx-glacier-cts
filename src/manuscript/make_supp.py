"""Writes supp_v2.txt (markup for build_docx.js) from result JSONs; nothing typed by hand except the deviation log."""
import json, glob, os, pandas as pd, numpy as np
R = '/home/claude/runs/'; g2 = json.load(open(R + 'GPRX_run_20261126_v1/gate2_results.json'))
gb = json.load(open(R + 'GPRX_v6/gbm6_results.json')); gx = json.load(open(R + 'GPRX_v6/gbm6x_results.json'))
cn = json.load(open(R + 'GPRX_v6/cnn/cnn6_results.json')); extra = json.load(open(R + 'GPRX_v6/cnn/cnn6_extra.json')) if os.path.exists(R + 'GPRX_v6/cnn/cnn6_extra.json') else {}
L = []; A = L.append
A('#T Supplementary Material — Learning the thermal structure of polythermal glaciers from ground-penetrating radar')
A('## S1. Deviations and audit log')
A('TABLE Table S1. All deviations from earlier decision records, and audit findings, in the order they were made. Decision records are internal text files with locally recorded SHA-256 hashes (Table S2); they are not an external pre-registration.')
A('# | Change | Reason | Effect on reported results')
for r in [
 ('1', 'Within-consensus-IQR coverage dropped as a metric', '58 % of traces have consensus IQR = 0, so the metric is degenerate', 'Not reported'),
 ('2', 'Frequency-standardized (M_fz) and two-stage (M2s) gradient boosting added after the main comparison', 'Gate 2 showed a frequency effect; both added under a new decision record', 'Reported as separate models'),
 ('3', 'CNN added as a model choice (record v3) with frozen architecture', 'Planned stage', '—'),
 ('4', 'F1: normalization used statistics of the held-out glacier (transductive, no labels)', 'Found in audit (record v6)', 'All affected models re-run with N_I; changes ≤ 0.002 for gradient boosting, CNN 0.061 → 0.063'),
 ('5', 'F2: CNN neighbour selection depended on label availability', 'Found in audit', 'Fixed in all v6 CNN runs'),
 ('6', 'F10: five glaciers have more than one antenna frequency; earlier cross-frequency splits divided traces, not glaciers', 'Found during audit (record v6, amendment 1, written before any v6 cross-frequency result)', 'Earlier cross-frequency results (one direction "passed") withdrawn; glacier-disjoint re-run: transfer fails'),
 ('7', 'GBM-ctx baseline added', 'Fairness: give gradient boosting the CNN’s lateral context', 'New baseline; CNN still better (Table 2)'),
 ('8', 'CNN context ablation (K = 0) and end-to-end run repeated', 'The first attempt was lost when the cloud runtime was reset', '{{K0_DEV}}'),
 ('9', 'End-to-end results under N_old (0.061, 0.076; seeds 0–1) superseded', 'Normalization fix', 'Replaced by the N_I run (Table 3)'),
 ('10', 'Repeated GPU runs of the same seed differ by about 0.001 MAE', 'Non-deterministic GPU kernels', 'Below every difference interpreted')]:
    A(' | '.join(r))
A('## S2. Decision records')
A('TABLE Table S2. Decision-record files released with the code (first 16 hex digits of SHA-256).')
A('File | Content | SHA-256 (prefix)')
desc = {'GATE1_CRITERIA': 'Screening gate', 'PREREG_v1': 'Main comparison', 'PREREG_v2_phase3': 'Robustness', 'PREREG_v3_phase4': 'Model choice incl. CNN',
        'PREREG_v4_phase5': 'CNN robustness', 'PREREG_v5_phase6': 'Temperate-only error analysis', 'PREREG_v6_audit': 'Leakage audit, decision rules D1–D5', 'PREREG_v6_amend1': 'Glacier-disjoint cross-frequency split'}
for f in sorted(glob.glob(R + 'GPRX_run_20261126_v1/*.sha256')) + [R + 'GPRX_v6/PREREG_v6_amend1.sha256']:
    k = os.path.basename(f)[:-7]
    if k in desc: A(f'{k}.txt | {desc[k]} | {open(f).read().split()[0][:16]}')
A('## S3. Per-glacier results')
pg = lambda d: pd.DataFrame(d).mean(axis=1)
T = pd.DataFrame({'B2f': pg({s: {g: v['B2f'] for g, v in g2[s]['per_glacier'].items()} if 'B2f' not in g2[s]['per_glacier'] else g2[s]['per_glacier']['B2f'] for s in '012'})})
for m in ('M2s_I', 'ctx_I', 'M2s_T'): T[m] = pg({s: gb[s]['per_glacier'][m] for s in '012'})
for s in '012': T[f'CNN s{s}'] = pd.Series(cn[f'lgo_NI_K8_s{s}']['per_glacier_mae'])
T['CNN N_T s0'] = pd.Series(cn['lgo_NT_K8_s0']['per_glacier_mae'])
if 'lgo_NI_K0_s0' in extra: T['CNN K0 s0'] = pd.Series(extra['lgo_NI_K0_s0']['per_glacier_mae'])
y = pd.read_parquet(R + 'GPRX_run_20261126_v1/gate2_preds_seed0.parquet').groupby('glacier').agg(f=('y', 'mean'), n=('y', 'size'))
T = y.join(T).sort_values('f')
A('TABLE Table S3. Leave-one-glacier-out MAE of temperate fraction for each held-out glacier. f: glacier-mean consensus temperate fraction; n: traces. Baselines: mean of seeds 0–2; M2s, GBM-ctx and CNN under N_I unless stated.')
cols = list(T.columns); A('Glacier | ' + ' | '.join(c.replace('_I', '').replace('ctx', 'GBM-ctx') for c in cols))
for g, r in T.iterrows(): A(g.replace('_', ' ') + ' | ' + ' | '.join(f'{int(v)}' if c == 'n' else f'{v:.3f}' for c, v in r.items()))
A('Macro mean | ' + ' | '.join('—' if c in ('f', 'n') else f'{T[c].mean():.3f}' for c in cols))
A('## S4. Cross-frequency transfer, per seed')
A('TABLE Table S4. Glacier-disjoint transfer (7 glaciers surveyed only at 25 MHz; 11 only at 100 MHz). Gradient boosting: seeds 0–2; CNN: seed 0.')
A('Direction | Model | N_I | N_T')
for d in ('25->100', '100->25'):
    for m in ('Mfz', 'M2s'):
        A(f'{d.replace("->", " → ")} MHz | {m.replace("Mfz", "M_fz")} | ' + ', '.join(f'{gx[s][d][m + "_I"]:.3f}' for s in '012') + ' | ' + ', '.join(f'{gx[s][d][m + "_T"]:.3f}' for s in '012'))
    A(f'{d.replace("->", " → ")} MHz | GBM-ctx | ' + ', '.join(f'{gx[s][d]["ctx_I"]:.3f}' for s in '012') + ' | —')
    A(f'{d.replace("->", " → ")} MHz | CNN | {cn["xfreq_NI_K8_s0"][d]["macro_mae"]:.3f} (AUROC {cn["xfreq_NI_K8_s0"][d]["macro_auroc"]:.2f}) | {cn["xfreq_NT_K8_s0"][d]["macro_mae"]:.3f} (AUROC {cn["xfreq_NT_K8_s0"][d]["macro_auroc"]:.2f})')
A('## S5. Additional CNN metrics')
A('TABLE Table S5. CNN (K = 8) under N_I and N_T. CTS errors in metres; human: median inter-interpreter NMAD.')
A('Run | MAE | AUROC | CTS error, all traces (human 1.88) | CTS error, temperate traces (human 4.77) | Spearman, glacier means')
for k in ('lgo_NI_K8_s0', 'lgo_NI_K8_s1', 'lgo_NI_K8_s2', 'lgo_NT_K8_s0'):
    c = cn[k]; A(f'{k.replace("lgo_", "").replace("_K8", "")} | {c["macro_mae"]:.4f} | {c["macro_auroc"]:.3f} | {c["cts_err_m"]:.2f} | {c["temp_cts_err_m"]:.2f} | {c["glacier_spearman"]:.3f}')
for k in ('lgo_NI_K0_s0', 'e2e_NI_K8_s0'):
    if k in extra:
        c = extra[k]; A(f'{k.replace("lgo_", "")} | {c["macro_mae"]:.4f} | {c["macro_auroc"]:.3f} | {c["cts_err_m"]:.2f} | {c["temp_cts_err_m"]:.2f} | {c["glacier_spearman"]:.3f}')
open('/home/claude/work/gpr/ms/supp_v2.txt', 'w').write('\n'.join(L) + '\n'); print(len(L), 'lines')
