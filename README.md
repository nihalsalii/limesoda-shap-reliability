# Scale and model-dependence of SHAP explanations in soil spectroscopy

Code and results for the manuscript *"Scale and model dependence of Shapley explanations in soil
spectroscopy: a multi-dataset reliability analysis"*.

The analysis evaluates how reproducible SHAP explanations of soil spectral models are across
42 prediction tasks (SOC, pH and clay) from the 15 spectral datasets of the
[LimeSoDa](https://doi.org/10.1016/j.geoderma.2025.117337) benchmark, using CatBoost and a
one-dimensional CNN. Every reliability measure is compared with an explicit reference baseline:

| Measure | Reference baseline |
|---|---|
| Stability of aggregated explanations | random band groups of identical sizes |
| Agreement between model families | estimator noise ceiling (same model explained twice) and a retrained-network baseline |

## Repository structure

| File | Content |
|---|---|
| `common.py` | data loading, models, grouped (region-level) Kernel SHAP |
| `01_stability_and_accuracy.py` | TreeSHAP stability over 10 folds, aggregation, random-grouping baseline, out-of-fold R² |
| `02_cross_model_agreement.py` | region-level CatBoost vs 1D-CNN agreement, noise ceilings, seed baseline |
| `03_kernel_shap_check.py` | shows why band-level Kernel SHAP was not used for the model comparison |
| `04_statistics.py` | statistics of the original submission |
| `05_figures.py` | figures of the original submission |
| `06_mlp_exclusion_check.py` | preliminary MLP check that led to its exclusion (Supplementary Table S2) |
| `07_repeated_stability.py` | stability, random-grouping baseline and R² over 10 × 10-fold cross-validation, for raw, SNV and Savitzky–Golay first-derivative spectra |
| `08_repeated_agreement.py` | agreement between model families over repeated partitions, and the five-seed experiment |
| `09_ossl_validation.py` | nested OSSL subsamples (50–500 samples) |
| `10_physical_alignment.py` | enrichment of importance in reference absorption regions (Table 2) and top-ranked regions |
| `11_tabpfn_comparison.py` | supplementary TabPFN accuracy and explanation comparison (separate environment with `tabpfn==10.3.0`) |
| `run_all.py` | runs steps 1–6 of the original analysis |
| `run_revision.py`, `run_tabpfn.py` | run steps 7–9 and step 11 in parallel, with automatic resumption |
| `revision_data.py` | loaders that read the result files of steps 6–11 |
| `12_revision_statistics.py` | all statistics of the revised manuscript and Supporting Information; writes `results/revision_statistics.txt` and `results/revision_tables/` |
| `13_revision_figures.py` | Figures 1–5 and Figure S1 of the revised manuscript (`figures/revision/`) |
| `14_additional_checks.py` | null of the zero-exclusion measure, agreement and enrichment versus accuracy, enrichment by property and domain, shifted reference windows; writes `results/additional_checks.txt` |
| `15_disjoint_halves.py` | stability of CatBoost explanations between halves without common samples (Supporting Information, Section S3); writes `results/disjoint_halves_shard*.jsonl` |
| `results/` | per-task results used in the manuscript |
| `figures/` | figures of the original submission; `figures/revision/` contains those of the revised manuscript |

## Reproducing the results

The results were produced with **Python 3.10.20** on Windows. All package versions are pinned
exactly in `requirements.txt` (PyTorch is the CPU build, installed from the PyTorch index listed
in that file).

```bash
conda create -n limesoda python=3.10.20
conda activate limesoda
pip install -r requirements.txt
python run_all.py
```

To recompute the statistics and figures of the revised manuscript from the stored results
(a few seconds, no model fitting):

```bash
python 12_revision_statistics.py
python 13_revision_figures.py
python 14_additional_checks.py
```

To rerun the revision analyses themselves: `python run_revision.py raw` (steps 7 and 8,
ten repetitions; then `snv` and `sg1`), `python run_revision.py ossl --ossl-dir <path to OSSL
processed data>` (step 9), `python 10_physical_alignment.py`, `python 15_disjoint_halves.py 1` and, in a separate environment
with `pip install tabpfn==10.3.0`, `python run_tabpfn.py` (step 11). These steps take several
days on a desktop computer and resume automatically if interrupted.

LimeSoDa data are downloaded through the `LimeSoDa` Python package. Steps 1 and 2 take several
hours on a desktop computer; both resume automatically if interrupted. To recompute only the
statistics and figures from the stored results, run `python 04_statistics.py` and
`python 05_figures.py`.

All models use fixed random seeds. The reference environment is Python 3.10.20 with the versions
in `requirements.txt`. As an additional check, the results were also reproduced on Linux with
Python 3.13, with identical values up to floating-point precision; Python 3.13 is not the
reference environment.

## Citation

Please cite the article once published (citation will be added here).

## License

Code: MIT. LimeSoDa data: CC BY-SA 4.0 (see the LimeSoDa package).
