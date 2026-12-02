# Implementation Plan: GRYLD Prediction System — Experiment 2 Full Architecture Suite

This plan details the implementation of all machine learning, deep learning, Graph Neural Network (GNN), and multi-modal hybrid architectures specified in [`frameworks_infromation.txt`](file:///d:/Rajeev_Sir/F1/experiment_2/frameworks_infromation.txt) on the dataset [`Combined_data_weather.csv.xlsx`](file:///d:/Rajeev_Sir/F1/data/Combined_data_weather.csv.xlsx).

---

## User Review Required

> [!IMPORTANT]
> **Complete Suite of 19 Architectures & Ablations to Implement:**
> 1. **Statistical & Linear Baselines (A0–A1)**: Mean/Median Baseline, Linear Regression, Ridge, ElasticNet.
> 2. **Traditional ML Baselines (A2–A5)**: Random Forest, XGBoost, CatBoost, LightGBM.
> 3. **Deep Learning Baseline (A6)**: Deep MLP with categorical entity embeddings & feature group encoders.
> 4. **Graph Neural Networks (G1–G4)**: GCN, GraphSAGE, GAT (Multi-Head Attention), and HGT (Heterogeneous Graph Transformer).
> 5. **Hybrid Architectures (H1–H10)**:
>    - **H1**: GNN + MLP (Graph + Raw Feature Concatenation).
>    - **H2**: GAT + XGBoost.
>    - **H3**: GraphSAGE + XGBoost.
>    - **H4**: HGT + XGBoost.
>    - **H5**: GAT + Stage-Aware Transformer.
>    - **H6**: HGT + Stage-Aware Transformer.
>    - **H7**: GAT + Stage Transformer + XGBoost.
>    - **H8 (Primary Candidate)**: HGT + Stage-Aware Transformer + XGBoost.
>    - **H9**: Multi-Graph GNN (Genotype-Environment Graph + Similarity Graph + Stage Graph $\to$ Fusion $\to$ MLP).
>    - **H10 (Full Research Architecture)**: Multi-Graph GNN + Stage-Aware Transformer + XGBoost.
> 6. **Ablation Matrix (E1–E7)**: Rigorous component ablation (XGBoost, HGT, Transformer, HGT+XGBoost, HGT+Transformer, Transformer+XGBoost, Full Model).

---

## Proposed System Architecture

```mermaid
flowchart TD
    A[Raw Dataset: Combined_data_weather.csv.xlsx] --> B[Data Pipeline & Group Encoders]
    
    B --> C1[Group 1: Environmental Features]
    B --> C2[Group 2: Phenological Features]
    B --> C3[Group 3: Plant Morphology PH]
    B --> C4[Group 4: Grain Characteristic TGW]
    B --> C5[Group 5: Multi-Stage NDVI GC to M]
    B --> C6[Group 6: Multi-Stage Canopy Temp CT_H to M]
    B --> C7[Categorical Entities: Env, Genotype, Stage]

    C1 & C2 & C3 & C4 & C5 & C6 & C7 --> D[Graph Construction System]
    
    D --> G1[KNN Sample Similarity Graph]
    D --> G2[Genotype-Environment Bipartite Graph]
    D --> G3[Stage-Temporal Growth Graph]
    
    G1 & G2 & G3 --> H[GNN / HGT Encoders]
    H --> I[Stage-Aware Transformer]
    I --> J[Hybrid Multi-Modal Fusion]
    
    J --> K1[Neural MLP Head]
    J --> K2[XGBoost Gradient Boosting Head]
    
    K1 & K2 --> L[GRYLD Final Yield Prediction & Evaluation]
    L --> M[Results: Metrics Tables CSV/Markdown, 300 DPI Publication Figures, SHAP & Attention Explainability]
```

---

## Proposed Changes & File Layout

All code and experiment artifacts will be contained within [`d:\Rajeev_Sir\F1\experiment_2`](file:///d:/Rajeev_Sir/F1/experiment_2):

### 1. Data Pipeline & Feature Engineering
#### [NEW] [`experiment_2/src/data_pipeline.py`](file:///d:/Rajeev_Sir/F1/experiment_2/src/data_pipeline.py)
- Ingests `data/Combined_data_weather.csv.xlsx` (67,600 rows $\times$ 25 columns).
- Strips whitespace, encodes categorical columns (`Environment`, `Genotypes`, `Stages`).
- Segregates features into the 6 domain groups (Environment, Phenology, Plant, Grain, NDVI, Canopy Temperature).
- Implements strict data leakage prevention: Fits scalers only on training splits.
- Supports Random 80/20 split, 5-Fold Cross-Validation, and Environment holdout evaluation.

### 2. Feature Encoders & Deep Neural Baseline
#### [NEW] [`experiment_2/src/feature_encoders.py`](file:///d:/Rajeev_Sir/F1/experiment_2/src/feature_encoders.py)
- Specialized PyTorch encoders for each domain feature group.
- Entity embeddings for `Genotypes`, `Environment`, and `Stages`.
- Fusion layer combining dense representations.

#### [NEW] [`experiment_2/src/neural_models.py`](file:///d:/Rajeev_Sir/F1/experiment_2/src/neural_models.py)
- **A6 (Deep MLP)**: Multi-layer neural network with BatchNorm, LeakyReLU, and Dropout.
- **Stage-Aware Transformer**: Multi-head self-attention module capturing temporal growth progressions ($GC \to H \to A \to GF \to M$).

### 3. Graph Construction System
#### [NEW] [`experiment_2/src/graph_constructors.py`](file:///d:/Rajeev_Sir/F1/experiment_2/src/graph_constructors.py)
- **Design 1 & 2**: $k$-NN Observation Similarity Graph.
- **Design 3**: Genotype–Environment Heterogeneous Bipartite Graph (`HeteroData` with `genotype`, `environment`, and `('genotype', 'evaluated_in', 'environment')` edges).
- **Design 4**: Stage-temporal sequential graph linking growth stages.
- **Multi-Graph System**: Integrates GxE, Similarity, and Stage graphs for H9/H10.

### 4. Graph Neural Networks & Hybrid Architectures
#### [NEW] [`experiment_2/src/gnn_models.py`](file:///d:/Rajeev_Sir/F1/experiment_2/src/gnn_models.py)
- **G1 (GCN)**, **G2 (GraphSAGE)**, **G3 (GAT with Multi-Head Attention)**.
- **G4 (HGT)**: Heterogeneous Graph Transformer handling heterogeneous node & edge types.

#### [NEW] [`experiment_2/src/hybrid_models.py`](file:///d:/Rajeev_Sir/F1/experiment_2/src/hybrid_models.py)
- **H1 (GNN + MLP)**
- **H2 (GAT + XGBoost)**
- **H3 (GraphSAGE + XGBoost)**
- **H4 (HGT + XGBoost)**
- **H5 (GAT + Transformer)**
- **H6 (HGT + Transformer)**
- **H7 (GAT + Transformer + XGBoost)**
- **H8 (HGT + Stage Transformer + XGBoost)**
- **H9 (Multi-Graph GNN + MLP)**
- **H10 (Multi-Graph + Stage Transformer + XGBoost)**

### 5. Traditional ML Baselines & Ablations
#### [NEW] [`experiment_2/src/baselines_ml.py`](file:///d:/Rajeev_Sir/F1/experiment_2/src/baselines_ml.py)
- A0 (Mean/Median), A1 (Linear, Ridge, ElasticNet), A2 (Random Forest), A3 (XGBoost), A4 (CatBoost), A5 (LightGBM).

### 6. Training, Evaluation, Explainability & Master Orchestrator
#### [NEW] [`experiment_2/src/train_eval.py`](file:///d:/Rajeev_Sir/F1/experiment_2/src/train_eval.py)
- Metric engine: RMSE, MAE, $R^2$, Pearson $r$, MAPE.
- Target normalization ($N(0, 1)$ MSE optimization) with inverse scaling.

#### [NEW] [`experiment_2/src/explainability.py`](file:///d:/Rajeev_Sir/F1/experiment_2/src/explainability.py)
- SHAP feature importance extraction and attention weight visualization.

#### [NEW] [`experiment_2/run_experiment_2.py`](file:///d:/Rajeev_Sir/F1/experiment_2/run_experiment_2.py)
- Master script executing all models sequentially, collecting results, running ablations, saving CSV/LaTeX/Markdown tables and publication-ready figures.

---

## Results Generation Plan for Research Paper

All outputs will be saved to [`d:\Rajeev_Sir\F1\experiment_2\results`](file:///d:/Rajeev_Sir/F1/experiment_2/results):
1. **Summary Tables**:
   - `results/tables/all_models_comparison.csv` and `all_models_comparison.md` (A0 to A6, G1 to G4, H1 to H10).
   - `results/tables/ablation_study_table.csv` and `ablation_study_table.md` (E1 to E7).
2. **High-Resolution Figures (300 DPI)**:
   - `results/figures/model_r2_comparison.png`
   - `results/figures/model_rmse_comparison.png`
   - `results/figures/actual_vs_predicted_best_models.png`
   - `results/figures/ablation_study_comparison.png`
   - `results/figures/feature_importance_shap.png`
   - `results/figures/stage_transformer_attention_heatmap.png`
3. **Model Prediction Arrays**:
   - `results/predictions/*.npy` for downstream post-hoc statistical testing (e.g. Wilcoxon signed-rank / paired t-tests).

---

## Verification Plan

### Automated Execution
- Run `run_experiment_2.py` in `D:\Rajeev_Sir\F1\.venv`.
- Verify convergence of all neural & GNN models without memory errors or data leakage.
- Verify that all 19 model rows and 7 ablation rows are populated with valid metrics ($\text{RMSE}, \text{MAE}, R^2, \text{Pearson } r$).
- Verify that all tables and figures are generated at high resolution.
