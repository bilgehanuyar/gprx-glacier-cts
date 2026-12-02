# GPRX — temperate-ice fraction from GPR on unseen glaciers

Code for the manuscript *Learning the thermal structure of polythermal glaciers from ground-penetrating radar: a leakage-audited, leave-one-glacier-out benchmark on 23 Svalbard glaciers* ([Author name]; in preparation).

> Status: code accompanying a manuscript submitted to *Computers & Geosciences*. An archived release with a Zenodo DOI will be added.

## What it does

Predicts, for every GPR trace, the temperate-ice fraction *f* = CTS height / ice thickness, and evaluates every model by leave-one-glacier-out cross-validation on 23 Svalbard glaciers (129 profiles, 116,403 traces; Mannerfelt et al., 2026, doi:10.5281/zenodo.23101577, CC BY 4.0).

## Main results (inductive normalization N_I, macro MAE over 23 held-out glaciers)

| Model | MAE (mean of 3 seeds) |
|---|---|
| B2f scattering threshold (Schannwell et al. 2014-type) | 0.174 |
| M2s gradient boosting | 0.092 |
| GBM-ctx (M2s + ±8-trace lateral context) | 0.082 |
| CNN, single trace (K = 0) | 0.069 (seed 0) |
| CNN (K = 8) | 0.063 (0.061–0.066) |

The CNN beats M2s and GBM-ctx in all three seeds (paired glacier-bootstrap 95 % CI excludes 0). Glacier-disjoint cross-frequency transfer (25 ↔ 100 MHz) fails for all models (MAE 0.15–0.44). Within temperate ice the CTS-height error is 1.7 × the inter-interpreter spread.

## Layout

```
src/            CPU code: data conversion (convert.py), baselines and gradient boosting (gate1/gate2/phase3/phase4, gbm6.py, gbm6x.py),
                comparison and bootstrap (cmp_cnn.py), figures (figs/), Word builder for the manuscript tables (manuscript/)
colab/          GPU code for Google Colab: GPRX_v6_reproduce_colab.ipynb (reproduces the paper), cnn6_colab.py (v6, leakage-safe), bedx_colab.py.
                Superseded, kept for the record: GPRX_reproduce_colab.ipynb, cnn_colab.py, cnn5_colab.py, run_p*.sh (pre-audit pipeline, transductive normalization)
prereg/         decision-record text files and their SHA-256 hashes (internal records, not an external pre-registration)
results/        result JSONs: per-glacier MAE for every model and seed, paired bootstrap comparisons
docs/figures/   Fig. 1–3 as in the paper: Fig1_study_area_v2, Fig2_per_glacier_v6, Fig3_example_profiles (PNG 300 dpi + PDF) and the CSVs they are drawn from.
                Fig1_study_area.* is an earlier draft with incorrect per-glacier frequencies (superseded by _v2)
```

## Reproducing

The CPU scripts were run with data under `/home/claude/data/svalgpr/` (compact `.npz` files in `compact/`, labels in `dl/thickness_cts_points.arrow`); edit the path constants at the top of each script for your machine. The Colab scripts use `/content/gprx/`.


1. **Data** — nothing large is stored. `src/convert.py` streams each profile from the Zenodo archive (remote zip) and keeps a compact per-profile `.npz` (amplitude and scattering log-profiles on a 0.5 m grid, ≈ 100 MB in total).
2. **Baselines and gradient boosting (CPU)** — `python src/gbm6.py <outdir> 0,1,2` (≈ 1 h on 4 cores); `python src/gbm6x.py <outdir> 0,1,2` for cross-frequency.
3. **CNN (GPU)** — open `colab/GPRX_v6_reproduce_colab.ipynb` in Colab with a T4 GPU (it clones this repository, streams the data and runs the CNN), or run
   `python -c "MODE='lgo';NORM='I';K=8;SEED=0;exec(open('cnn6_colab.py').read())"` (≈ 95 min per seed on a T4).
   MODE ∈ {lgo, xfreq, e2e}; NORM ∈ {I, T}; K = lateral half-width.
4. **Figures** — `python src/figs/fig1_map.py <outdir>`, `fig2_perglacier.py`, `fig3_profiles.py`.

GPU runs are not bit-reproducible (cuDNN non-determinism); repeated runs of the same seed differ by about 0.001 MAE.

## License

MIT (see `LICENSE`). Data: CC BY 4.0 by the original authors.
# GPRX — temperate-ice fraction from GPR on unseen glaciers

Code for the manuscript *Learning the thermal structure of polythermal glaciers from ground-penetrating radar: a leakage-audited, leave-one-glacier-out benchmark on 23 Svalbard glaciers* ([Author name]; in preparation).

> Status: code accompanying a manuscript submitted to *Computers & Geosciences*. An archived release with a Zenodo DOI will be added.

## What it does

Predicts, for every GPR trace, the temperate-ice fraction *f* = CTS height / ice thickness, and evaluates every model by leave-one-glacier-out cross-validation on 23 Svalbard glaciers (129 profiles, 116,403 traces; Mannerfelt et al., 2026, doi:10.5281/zenodo.23101577, CC BY 4.0).

## Main results (inductive normalization N_I, macro MAE over 23 held-out glaciers)

| Model | MAE (mean of 3 seeds) |
|---|---|
| B2f scattering threshold (Schannwell et al. 2014-type) | 0.174 |
| M2s gradient boosting | 0.092 |
| GBM-ctx (M2s + ±8-trace lateral context) | 0.082 |
| CNN, single trace (K = 0) | 0.069 (seed 0) |
| CNN (K = 8) | 0.063 (0.061–0.066) |

The CNN beats M2s and GBM-ctx in all three seeds (paired glacier-bootstrap 95 % CI excludes 0). Glacier-disjoint cross-frequency transfer (25 ↔ 100 MHz) fails for all models (MAE 0.15–0.44). Within temperate ice the CTS-height error is 1.7 × the inter-interpreter spread.

## Layout

```
src/            CPU code: data conversion (convert.py), baselines and gradient boosting (gate1/gate2/phase3/phase4, gbm6.py, gbm6x.py),
                comparison and bootstrap (cmp_cnn.py), figures (figs/), Word builder for the manuscript tables (manuscript/)
colab/          GPU code for Google Colab: cnn6_colab.py (v6, leakage-safe), bedx_colab.py, run_p*.sh, GPRX_reproduce_colab.ipynb
prereg/         decision-record text files and their SHA-256 hashes (internal records, not an external pre-registration)
results/        result JSONs: per-glacier MAE for every model and seed, paired bootstrap comparisons
docs/figures/   Fig. 1–3 (PNG 300 dpi + PDF) and the CSVs they are drawn from
```

## Reproducing

The CPU scripts were run with data under `/home/claude/data/svalgpr/` (compact `.npz` files in `compact/`, labels in `dl/thickness_cts_points.arrow`); edit the path constants at the top of each script for your machine. The Colab scripts use `/content/gprx/`.


1. **Data** — nothing large is stored. `src/convert.py` streams each profile from the Zenodo archive (remote zip) and keeps a compact per-profile `.npz` (amplitude and scattering log-profiles on a 0.5 m grid, ≈ 100 MB in total).
2. **Baselines and gradient boosting (CPU)** — `python src/gbm6.py <outdir> 0,1,2` (≈ 1 h on 4 cores); `python src/gbm6x.py <outdir> 0,1,2` for cross-frequency.
3. **CNN (GPU)** — open `colab/GPRX_reproduce_colab.ipynb` in Colab with a T4 GPU, or run
   `python -c "MODE='lgo';NORM='I';K=8;SEED=0;exec(open('cnn6_colab.py').read())"` (≈ 95 min per seed on a T4).
   MODE ∈ {lgo, xfreq, e2e}; NORM ∈ {I, T}; K = lateral half-width.
4. **Figures** — `python src/figs/fig1_map.py <outdir>`, `fig2_perglacier.py`, `fig3_profiles.py`.

GPU runs are not bit-reproducible (cuDNN non-determinism); repeated runs of the same seed differ by about 0.001 MAE.

## License

MIT (see `LICENSE`). Data: CC BY 4.0 by the original authors.
