# GRYLD Prediction Pipeline — Experiment 3

[![Python 3.10](https://img.shields.io/badge/python-3.10-blue.svg)](https://www.python.org/downloads/release/python-3100/)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.12.1%2Bcu113-orange.svg)](https://pytorch.org/)
[![PyG](https://img.shields.io/badge/PyG-2.3.1-green.svg)](https://pyg.org/)
[![License](https://img.shields.io/badge/license-MIT-lightgrey.svg)](LICENSE)

A dedicated, reproducible deep learning and machine learning benchmark pipeline for **Grain Yield (`GRYLD`)** prediction across Genotype $\times$ Environment ($G \times E$) trials. This pipeline benchmarks the **10 top-performing models** identified in prior research, spanning Stage-Aware Growth Transformers, Relational Graph Neural Networks (GAT and Heterogeneous HGT), Gradient Boosted Trees (CatBoost, LightGBM, XGBoost), and Multi-Modal Hybrid Architecture.

---

## Table of Contents

- [Overview](#overview)
- [The 10 Benchmarked Models](#the-10-benchmarked-models)
- [Dataset & Feature Hierarchy](#dataset--feature-hierarchy)
- [Pipeline Architecture](#pipeline-architecture)
- [Directory Structure](#directory-structure)
- [Installation & Environment Setup](#installation--environment-setup)
- [Execution Modes](#execution-modes)
  - [1. Standard 5-Fold Cross-Validation (`run_experiment_3_cv.py`)](#1-standard-5-fold-cross-validation-run_experiment_3_cvpy)
  - [2. Quick Sanity Check (`--quick_test`)](#2-quick-sanity-check---quick_test)
  - [3. Single 80/20 Holdout Split (`run_experiment_3.py`)](#3-single-8020-holdout-split-run_experiment_3py)
- [Generated Outputs & Excel Reports](#generated-outputs--excel-reports)
- [Key Metrics Evaluated](#key-metrics-evaluated)

---

## Overview

Predicting crop grain yield under fluctuating climatic conditions requires capturing:
1. **Dynamic phenology transitions** across canopy development stages.
2. **Relational environmental interactions** across trials and genotypes ($G \times E$).
3. **Tabular non-linear interactions** among weather and agronomic traits.

This pipeline provides two reproducible evaluation modes:
- **Standard 5-Fold Cross-Validation (`KFold`)**: Partitions all 67,600 samples across 5 folds so every observation is evaluated out-of-fold exactly once, reporting Mean $\pm$ Standard Deviation.
- **Single 80/20 Holdout Split**: Rapid benchmark split for model tuning and iteration.

---

## The 10 Benchmarked Models

| # | Model ID | Category | Architecture Description |
|---|---|---|---|
| 1 | **Transformer** | Deep Learning | **Stage-Aware Growth Transformer**: Models temporal canopy transitions across 5 phenological stages (`GC` $\to$ `H` $\to$ `A` $\to$ `GF` $\to$ `M`) with self-attention and attentive pooling. |
| 2 | **G3: GAT** | Graph Neural Network | **Multi-Head Graph Attention Network**: 4-head attention over a $k$-NN ($k=5$) trait-space observation similarity graph. |
| 3 | **G4: HGT** | Graph Neural Network | **Heterogeneous Graph Transformer**: Evaluates bipartite $G \times E$ relations linking genotypes and environments with multi-trait edge features. |
| 4 | **H9: GNN** | Hybrid Model | **Multi-Graph GNN Ensemble**: Blends representations from the continuous similarity graph (G3) and bipartite structural graph (G4). |
| 5 | **A4: CatBoost** | Traditional ML | **CatBoost Regressor**: Oblivious decision trees with symmetric split regularization. |
| 6 | **A5: LightGBM** | Traditional ML | **LightGBM Regressor**: Histogram-based gradient boosting with leaf-wise tree growth. |
| 7 | **A3: XGBoost** | Traditional ML | **XGBoost Regressor**: Depth-wise gradient boosted trees with second-order gradients. |
| 8 | **H7: GAT + Trans + XGBoost** | Hybrid Model | Concatenates GAT relational embeddings + Stage Transformer temporal embeddings with raw features into an XGBoost regression head. |
| 9 | **H10: GNN + Trans + XGBoost** | Hybrid Model | Concatenates Multi-Graph embeddings (HGT + GAT) + Stage Transformer embeddings into an XGBoost regression head. |
| 10 | **H8: HGT + Trans + XGBoost** | Hybrid Model | **Primary Candidate**: Fuses Heterogeneous Bipartite GxE embeddings + Stage Transformer temporal embeddings into an XGBoost regression head. |

---

## Dataset & Feature Hierarchy

- **File**: `experiment_3/data/Combined_data_weather.csv.xlsx`
- **Total Records**: 67,600 observations
- **Entities**: 24 Environments, 520 Genotypes, 6 Growth Stages
- **Target**: `GRYLD` (Grain Yield)

### Feature Domain Groups

- **Environment Weather** (6 variables): `Temperature`, `Relative Humidity`, `Bright sunshine hours`, `Rainfall`, `Evaporation`, `Wind speed`
- **Phenology** (4 variables): `DTB`, `DTHD`, `DAYSFL`, `DAYSMT`
- **Plant Morphology** (1 variable): `PH` (Plant Height)
- **Grain Traits** (1 variable): `TGW` (Thousand Grain Weight)
- **Multi-Stage NDVI** (5 stages): `NDVI_GC` (Germination), `NDVI_H` (Heading), `NDVI_A` (Anthesis), `NDVI_GF` (Grain Filling), `NDVI_M` (Maturity)
- **Canopy Temperature (CT)** (4 stages): `CT_H`, `CT_A`, `CT_GF`, `CT_M`
- **Categoricals**: `Environment`, `Genotypes`, `Stages` (label-encoded into integer codes)

---

## Pipeline Architecture

```
                  ┌───────────────────────────────────────────────┐
                  │ Raw Dataset: Combined_data_weather.csv.xlsx   │
                  │   (67,600 Samples | 24 Envs | 520 Genotypes)  │
                  └──────────────────────┬────────────────────────┘
                                         │
                         ┌───────────────┴───────────────┐
                         ▼                               ▼
                 [Mode 1: 5-Fold CV]             [Mode 2: 80/20 Holdout]
                 run_experiment_3_cv.py            run_experiment_3.py
                         │                               │
                         └───────────────┬───────────────┘
                                         │ Leakage-Free Preprocessing
                                         │ (StandardScaler fitted strictly on Train split)
                                         ▼
            ┌────────────────────────────┼────────────────────────────┐
            ▼                            ▼                            ▼
  [Temporal Modeling]          [Relational Modeling]          [Tabular Trees]
   Stage-Aware Transformer      k-NN Graph (G3: GAT)           A4: CatBoost
   (NDVI + CT Stages)           Bipartite GxE (G4: HGT)        A5: LightGBM
                                Multi-Graph Ensemble (H9)      A3: XGBoost
            │                            │                            │
            └────────────────────────────┼────────────────────────────┘
                                         │ Latent Embeddings Fusion
                                         ▼
                               [Multi-Modal Hybrids]
                             H7: GAT + Trans + XGBoost
                             H10: GNN + Trans + XGBoost
                             H8: HGT + Trans + XGBoost (Primary Candidate)
                                         │
                                         ▼
                       [Unified Evaluation & Logging]
                         - Out-Of-Fold (OOF) Concatenation
                         - Multi-Sheet Excel Workbooks
                         - 300 DPI Publication Visualizations
```

---

## Directory Structure

```text
experiment_3/
├── data/
│   └── Combined_data_weather.csv.xlsx     # Dataset file (relative path resolution)
├── src/
│   ├── __init__.py                        # Package initialization
│   ├── data_pipeline.py                   # Data loader, clean imputation, 80/20 & K-Fold generator
│   ├── graph_constructors.py              # k-NN similarity graph & HeteroData GxE bipartite graph
│   ├── models.py                          # 10 model definitions (Transformer, PyG GNNs, Trees, Hybrids)
│   ├── train_eval.py                      # Training loops, loss recorders, metric evaluations
│   └── utils.py                           # Excel export utilities and 300 DPI publication plots
├── results/                               # Generated from single 80/20 run
│   ├── figures/                           # 300 DPI loss curves, bar charts, scatter grids
│   ├── losses/                            # training_loss_history.xlsx
│   ├── predictions/                       # model_predictions.xlsx
│   └── tables/                            # all_models_comparison.xlsx / .csv / .md
├── results_cv/                            # Generated from 5-Fold CV run
│   ├── figures/                           # 300 DPI bar charts with error bars, OOF scatter plots
│   ├── predictions/                       # cv_oof_predictions.xlsx (all 67,600 samples)
│   └── tables/                            # cv_models_comparison.xlsx (3 sheets) / .csv / .md
├── implementation_plan.md                 # System specification and architecture design
├── requirements.txt                       # Locked dependencies
├── run_experiment_3.py                    # Master script for single 80/20 holdout
├── run_experiment_3_cv.py                 # Master script for 5-Fold cross-validation
└── README.md                              # Pipeline documentation
```

---

## Installation & Environment Setup

### 1. Prerequisites
- **Python**: 3.10.x
- **OS**: Windows / Linux / macOS
- **Hardware**: CUDA-compatible GPU recommended (CPU execution is fully supported)

### 2. Activate Virtual Environment
```powershell
# From workspace root
.\.venv\Scripts\activate
```

### 3. Install Required Libraries
```powershell
pip install -r experiment_3\requirements.txt
```

*Key Packages Installed:*
- `torch>=1.12.1`
- `torch_geometric==2.3.1`
- `xgboost>=2.0.0`
- `lightgbm>=4.0.0`
- `catboost>=1.2.0`
- `scikit-learn>=1.3.0`
- `openpyxl>=3.1.0`
- `pandas`, `numpy`, `scipy`, `matplotlib`, `seaborn`

---

## Execution Modes

All file paths in the pipeline are **relative** and auto-resolve from the script location.

### 1. Standard 5-Fold Cross-Validation (`run_experiment_3_cv.py`)

Executes the complete 5-fold evaluation across all 10 models (50 training runs). Generates out-of-fold predictions for all 67,600 samples and aggregate Mean $\pm$ Std tables.

```powershell
python experiment_3\run_experiment_3_cv.py
```

#### Optional CLI Arguments
```powershell
python experiment_3\run_experiment_3_cv.py `
    --n_splits 5 `
    --epochs_trans 60 `
    --epochs_gnn 80 `
    --trees 250 `
    --data_path experiment_3\data\Combined_data_weather.csv.xlsx
```

---

### 2. Quick Sanity Check (`--quick_test`)

Runs a fast 2-fold sanity verification with reduced epochs (2 epochs, 10 trees) to verify dependencies, graph construction, embedding extraction, and Excel saving in ~1-2 minutes:

```powershell
python experiment_3\run_experiment_3_cv.py --quick_test
```

---

### 3. Single 80/20 Holdout Split (`run_experiment_3.py`)

Executes the traditional 80% train / 20% test split. Produces per-epoch loss curves and logs convergence history:

```powershell
python experiment_3\run_experiment_3.py
```

---

## Generated Outputs & Excel Reports

### 1. 5-Fold CV Artifacts (`experiment_3/results_cv/`)

| File Path | Description |
|---|---|
| `tables/cv_models_comparison.xlsx` | **3-Sheet Master Workbook**:<br>• `CV_Summary_Mean_Std`: Mean $\pm$ Std across the 5 folds for all models.<br>• `All_Folds_Detailed`: Individual metric records for Fold 1 through Fold 5.<br>• `OOF_Overall_Metrics`: Overall evaluation on all 67,600 concatenated predictions. |
| `tables/cv_models_comparison_summary.csv` | Machine-readable table containing Mean and Std metrics. |
| `tables/cv_models_comparison_summary.md` | Markdown table formatted for documentation and reporting. |
| `predictions/cv_oof_predictions.xlsx` | Complete predictions for **all 67,600 rows** including Ground Truth (`Actual_GRYLD`), individual model predictions, and residuals, with environment/genotype metadata. |
| `figures/cv_model_r2_comparison.png` | 300 DPI horizontal bar chart of $R^2$ scores with error bars ($\pm \text{std}$). |
| `figures/cv_model_rmse_comparison.png` | 300 DPI horizontal bar chart of RMSE scores with error bars ($\pm \text{std}$). |
| `figures/actual_vs_predicted_grid.png` | Multi-panel 300 DPI actual vs. predicted regression scatter plots. |

### 2. Single 80/20 Run Artifacts (`experiment_3/results/`)

| File Path | Description |
|---|---|
| `tables/all_models_comparison.xlsx` | Standardized metrics for all 10 models on the 20% holdout test set. |
| `losses/training_loss_history.xlsx` | Loss values recorded per epoch/iteration across all models. |
| `predictions/model_predictions.xlsx` | Holdout predictions, residuals, and residual summary statistics. |
| `figures/training_loss_curves.png` | 300 DPI convergence curves for trainable models. |
| `figures/stage_transformer_attention.png` | Attention weight distribution across the 5 phenological growth stages. |

---

## Key Metrics Evaluated

All models are evaluated on 5 standardized regression metrics:

1. **Root Mean Squared Error (RMSE)**:
   $$\text{RMSE} = \sqrt{\frac{1}{N}\sum_{i=1}^N (y_i - \hat{y}_i)^2}$$
2. **Mean Absolute Error (MAE)**:
   $$\text{MAE} = \frac{1}{N}\sum_{i=1}^N |y_i - \hat{y}_i|$$
3. **Coefficient of Determination ($R^2$)**:
   $$R^2 = 1 - \frac{\sum (y_i - \hat{y}_i)^2}{\sum (y_i - \bar{y})^2}$$
4. **Pearson Correlation Coefficient ($r$)**:
   $$r = \frac{\sum (y_i - \bar{y})(\hat{y}_i - \bar{\hat{y}})}{\sqrt{\sum (y_i - \bar{y})^2 \sum (\hat{y}_i - \bar{\hat{y}})^2}}$$
5. **Mean Absolute Percentage Error (MAPE)**:
   $$\text{MAPE} = \frac{100\%}{N}\sum_{i=1}^N \left|\frac{y_i - \hat{y}_i}{y_i}\right|$$

---

## Authors & Citation

Developed for the **GRYLD Prediction System Benchmark** (Experiment 3).
For research use, verify reproducibility using `python experiment_3/run_experiment_3_cv.py --quick_test`.
