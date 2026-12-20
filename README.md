# Rat liver tissue classification using single-cell FLIM

[Report (PDF)](report/report.pdf) · [Notebook](notebooks/ida_proj.ipynb) · [LaTeX source](report/main.tex) · [Results](results/metrics/) · [Reproducibility checks](report/supplement/)

Can fluorescence lifetime imaging microscopy (FLIM) measurements from one cell distinguish normal rat liver, steatosis and fibrosis? We compared five classifiers using **9,834 cells from 104 microscopy fields**. Each cell inherits its source image’s tissue label.

## What changes when entire images are held out?

For k-nearest neighbors, balanced accuracy fell from **78.47%** with random cell splits to **60.49%** with whole fields held out and **58.86%** with whole filename groups held out. The same field can contribute cells to both training and testing under a random cell split.

![Balanced accuracy, accuracy and macro F1 across cell, field and prefix splits](report/figures/comparison.png)

The three designs use five outer folds and three inner folds. Each classifier is tuned on the training portion of each outer fold. Balanced accuracy is the mean of the three class recalls, computed from [pooled out-of-fold predictions](results/metrics/oof_predictions.csv).

## Results on held-out filename groups

| Classifier | Balanced accuracy | Normal recall | Steatosis recall | Fibrosis recall |
|---|---:|---:|---:|---:|
| k-nearest neighbors | **58.86%** | 74.97% | 61.76% | 39.85% |
| Logistic regression with RBF features | 58.41% | 72.70% | 58.29% | **44.24%** |
| Random forest | 58.22% | 72.46% | 64.06% | 38.13% |
| Additive spline logistic regression | 58.09% | 75.17% | 65.29% | 33.81% |
| Linear logistic regression | 56.38% | 76.49% | 74.04% | 18.60% |
| Majority-class baseline | 33.33% | 0.00% | 100.00% | 0.00% |

The kNN lead over RBF logistic regression was 0.45 percentage points. The paired 95% bootstrap interval ranged from −3.03 to +3.57 points. All ten [pairwise intervals](results/metrics/paired_model_comparison.csv) for balanced accuracy included zero, so the data do not establish a clear winner. The bootstrap resamples the 26 filename groups 10,000 times with predictions held fixed.

Two limitations affect interpretation.

- Filename prefixes may combine different animals or split observations from the same animal. Animal-level performance remains unknown.
- One field has a `CCl4` filename and 83 steatosis labels. Excluding those cells from scoring lowered balanced accuracy by 0.17–0.30 percentage points across the five classifiers and preserved their order. The [sensitivity analysis](report/supplement/field_sensitivity.csv) keeps the original labels and trained models.

## Reproduce the study

Use Python 3.13 in a fresh virtual environment. From the repository root, install the [pinned packages](requirements.txt) and open the notebook in a Jupyter-compatible editor. Select that environment as the kernel.

```sh
python -m pip install -r requirements.txt
```

For a standalone JupyterLab session, install the editor separately.

```sh
python -m pip install jupyterlab
python -m jupyter lab notebooks/ida_proj.ipynb
```

Run the notebook in order. It downloads [liver_FLIM_data.csv from Zenodo](https://doi.org/10.5281/zenodo.19678567) if needed and checks its MD5 digest. For offline use, place the CSV in `data/raw/`. Training writes the [analysis configuration](results/analysis_configuration.json), [metric tables](results/metrics/) and local search caches.

### Check the published results without retraining

With the original CSV in place, run the following command from the repository root.

```sh
python report/supplement/reproduce.py .
```

This checks fold membership, tied kNN votes and all ten paired balanced accuracy intervals. It regenerates the [supplementary data](report/supplement/), including the analysis of the disputed field. The [report build instructions](report/README.txt) explain how to compile the PDF without running Python.

## Data attribution

Shchechkin, Rodimova, Elagin and Bardina (2026). [FLIM data obtained manually and automatically](https://doi.org/10.5281/zenodo.19678567). Zenodo, version 1. The source data are distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). This project uses the automatic liver export and provides derived predictions, tables and figures.
