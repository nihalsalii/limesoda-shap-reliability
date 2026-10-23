# Scale and model-dependence of SHAP explanations in soil spectroscopy

Code and results for the manuscript *"Scale and Model-Dependence of SHAP Explanations in Soil
Spectroscopy: A Systematic Reliability Analysis on the LimeSoDa Benchmark"*.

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
| `04_statistics.py` | all statistics and Table 1 |
| `05_figures.py` | Figures 1–5 |
| `run_all.py` | runs all steps |
| `results/` | per-task results used in the manuscript |
| `figures/` | figures as submitted |

## Reproducing the results

```bash
conda create -n limesoda python=3.10
conda activate limesoda
pip install -r requirements.txt
python run_all.py
```

LimeSoDa data are downloaded through the `LimeSoDa` Python package. Steps 1 and 2 take several
hours on a desktop computer; both resume automatically if interrupted. To recompute only the
statistics and figures from the stored results, run `python 04_statistics.py` and
`python 05_figures.py`.

All models use fixed random seeds. Results were reproduced on Windows (Python 3.10) and Linux
(Python 3.13) with identical values up to floating-point precision.

## Citation

Please cite the article once published (citation will be added here).

## License

Code: MIT. LimeSoDa data: CC BY-SA 4.0 (see the LimeSoDa package).
