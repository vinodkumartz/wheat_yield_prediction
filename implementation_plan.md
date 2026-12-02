# Implementation Plan: GRYLD Prediction System — Experiment 3 (Selected Models Pipeline)

This plan details the implementation of a dedicated, streamlined pipeline in `experiment_3` focused exclusively on the **10 selected models** identified in `all_models_comparison.csv`.

---

## User Review Required

> [!IMPORTANT]
> **The 10 Selected Models to Retrain in Experiment 3:**
> 1. **Transformer**: Deep Learning Stage-Aware Growth Transformer
> 2. **G3: GAT**: Graph Attention Network with Multi-Head Attention
> 3. **H9: GNN**: Multi-Graph GNN Hybrid (GxE Bipartite + Similarity Graph)
> 4. **G4: HGT**: Heterogeneous Graph Transformer (GxE Bipartite)
> 5. **A4: CatBoost**: CatBoost Regressor
> 6. **A5: LightGBM**: LightGBM Regressor
> 7. **A3: XGBoost**: XGBoost Regressor
> 8. **H7: GAT + Transformer + XGBoost**: Hybrid Relational-Temporal Boosted Model
> 9. **H10: GNN + Transformer + XGBoost**: Full Multi-Graph + Stage Transformer + XGBoost
> 10. **H8: HGT + Transformer + XGBoost**: Primary Candidate Heterogeneous Hybrid
> 
> *All non-selected models (e.g. Mean, Median, Linear Regression, Ridge, ElasticNet, Random Forest, Deep MLP, GCN, GraphSAGE, H1, H2, H3, H5, H6) are excluded from this pipeline.*

> [!NOTE]
> **Excel Logging & Graph Exports:**
> - **Predictions Excel Sheet (`model_predictions.xlsx`)**: Contains ground truth `Actual_GRYLD` alongside individual test predictions and residuals for all 10 models.
> - **Loss History Excel Sheet (`training_loss_history.xlsx`)**: Records train and validation loss at every epoch / boosting iteration for each model.
> - **Comparison Metrics Excel Sheet (`all_models_comparison.xlsx`)**: Standardized research metrics (RMSE, MAE, $R^2$, Pearson $r$, MAPE).
> - **Visualizations (`results/figures/`)**:
>   1. `training_loss_curves.png`: Training & validation loss convergence across epochs/iterations.
>   2. `model_r2_comparison.png` & `model_rmse_comparison.png`: Metric comparison barplots.
>   3. `actual_vs_predicted_grid.png`: Actual vs. predicted scatter plots for key models.
>   4. `stage_transformer_attention.png`: Self-attention weights across phenological stages.

---

## Proposed System Architecture & Workflow

```mermaid
flowchart TD
    A[Raw Dataset: Combined_data_weather.csv.xlsx] --> B[Data Pipeline: data_pipeline.py]
    B --> C[Zero-Leakage 80/20 Train/Test Split & Scaler Fitting]
    
    C --> D1[Graph System: graph_constructors.py]
    D1 --> D2[k-NN Similarity Graph & Bipartite GxE HeteroData]
    
    C --> M1[1. Stage-Aware Transformer]
    D2 --> M2[2. G3: GAT Multi-Head]
    D2 --> M3[3. G4: HGT Bipartite]
    D2 --> M4[4. H9: Multi-Graph GNN]
    C --> M5[5. A4: CatBoost]
    C --> M6[6. A5: LightGBM]
    C --> M7[7. A3: XGBoost]
    
    M1 & M2 & M7 --> M8[8. H7: GAT + Trans + XGBoost]
    M1 & M3 & M7 --> M9[9. H8: HGT + Trans + XGBoost]
    M1 & M2 & M3 & M7 --> M10[10. H10: Multi-Graph + Trans + XGBoost]
    
    M1 & M2 & M3 & M4 & M5 & M6 & M7 & M8 & M9 & M10 --> E[Unified Evaluator & Excel Logger: train_eval.py]
    
    E --> F1[Excel: model_predictions.xlsx]
    E --> F2[Excel: training_loss_history.xlsx]
    E --> F3[Excel: all_models_comparison.xlsx]
    E --> F4[Figures: Loss Curves, R², RMSE, Scatter Plots]
```

---

## Proposed Implementation Steps

### 1. Dedicated Source Modules in `experiment_3/src/`
- **`data_pipeline.py`**: Clean dataset loader with leakage-free 80/20 train/test split, feature groupings, categorical encoding, and target standardization.
- **`models.py`**: Clean definitions of only the selected 10 models (Transformer, GAT, HGT, Multi-Graph GNN, CatBoost, LightGBM, XGBoost, and the H7, H8, H10 hybrid models).
- **`graph_constructors.py`**: PyTorch Geometric $k$-NN Similarity Graph & Bipartite Heterogeneous GxE Graph constructors.
- **`train_eval.py`**: Training engine with per-epoch and per-iteration loss recording, metric calculation, and Excel workbook compilation.
- **`utils.py`**: Publication-grade plotting for loss convergence curves, model metric comparisons, actual vs. predicted regression fits, and Excel export utilities.

### 2. Execution Scripts
- **`run_experiment_3.py`**: Executes the single 80/20 train/test holdout evaluation for all 10 selected models. Results saved to `results/`.
- **`run_experiment_3_cv.py`**: Executes the **Standard 5-Fold Cross-Validation (`KFold`)** where every observation is evaluated out-of-fold exactly once. Results saved to `results_cv/`.

### 3. Generated Artifacts
- **Single 80/20 Run (`experiment_3/results/`)**:
  - `results/tables/all_models_comparison.xlsx`, `all_models_comparison.csv`, `all_models_comparison.md`
  - `results/predictions/model_predictions.xlsx` (Ground truth, 10 model predictions, residuals)
  - `results/losses/training_loss_history.xlsx` (Epoch/iteration loss curves)
  - `results/figures/` (300 DPI loss curves, bar comparisons, scatter grids)
- **5-Fold CV Run (`experiment_3/results_cv/`)**:
  - `results_cv/tables/cv_models_comparison.xlsx` (Sheets: `CV_Summary_Mean_Std`, `All_Folds_Detailed`, `OOF_Overall_Metrics`)
  - `results_cv/tables/cv_models_comparison_summary.csv` & `cv_models_comparison_summary.md`
  - `results_cv/predictions/cv_oof_predictions.xlsx` (All 67,600 out-of-fold predictions & residuals)
  - `results_cv/figures/cv_model_r2_comparison.png` & `cv_model_rmse_comparison.png` (300 DPI bar charts with error bars)
  - `results_cv/figures/actual_vs_predicted_grid.png` (OOF scatter plots)

---

## Verification Plan

### Automated Verification
1. **Single 80/20 Split**:
   - `python experiment_3/run_experiment_3.py`
2. **Standard 5-Fold Cross-Validation**:
   - `python experiment_3/run_experiment_3_cv.py`
   - Fast sanity test: `python experiment_3/run_experiment_3_cv.py --quick_test`
