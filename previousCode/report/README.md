# Experiment 2: Master Research Report & Documentation Index

This directory contains the complete, publication-grade documentation of the **GRYLD Multi-Modal Architecture Suite (Experiment 2)** executed on the multi-environmental agricultural dataset [`data/Combined_data_weather.csv.xlsx`](file:///d:/Rajeev_Sir/F1/data/Combined_data_weather.csv.xlsx).

---

## 📑 Report Structure & Modules

The documentation is organized into three comprehensive standalone modules:

### 1. [Data Preparation and Processing](file:///d:/Rajeev_Sir/F1/experiment_2/report/data_preparation_and_processing.md)
*   **Dataset Overview**: Breakdown of 67,600 experimental observation records across 24 Environments, 520 Genotypes, and 6 Stages.
*   **Feature Taxonomy & Dictionary**: Detailed descriptions and biological relevance for the 6 domain groups (Environmental Weather, Phenological Traits, Plant Morphology, Grain Characteristics, Multi-Stage NDVI, and Multi-Stage Canopy Temperature).
*   **Data Cleaning & Encoding**: Sanitization of whitespace anomalies and categorical entity integer mappings.
*   **Leakage-Free Normalization**: Mathematical specification of training-set-only parameter estimation ($\mu_j, \sigma_j$) and target standardization.
*   **Splitting Strategies**: Holdout 80/20 partition, Leave-One-Environment-Out (LOEO), and Leave-One-Genotype-Out (LOGO) cross-validation schemes.

### 2. [Methodology and Architectures](file:///d:/Rajeev_Sir/F1/experiment_2/report/methodology_and_architectures.md)
*   **Master Architecture Hierarchy**: Blueprint of all 19 model configurations.
*   **Baseline Models (A0 – A6)**: Statistical baselines (Mean, Median), Linear models (OLS, Ridge, ElasticNet), Traditional Tree-based ensembles (Random Forest, XGBoost, CatBoost, LightGBM), and Deep MLP with group feature encoders and categorical entity embeddings.
*   **Stage-Aware Growth Transformer**: Multi-head self-attention formulation modeling sequential physiological transitions ($GC \to H \to A \to GF \to M$).
*   **Graph Construction Paradigms**: $k$-NN Observation Similarity Graphs, Bipartite Genotype–Environment Heterogeneous Graphs (`HeteroData`), and Multi-Graph Systems.
*   **Graph Neural Networks (G1 – G4)**: GCN, GraphSAGE, Multi-Head GAT, and Heterogeneous Graph Transformer (HGT) message-passing equations.
*   **Multi-Modal Hybrid Architectures (H1 – H10)**: Comprehensive formulations for relational-tree hybrids, including Primary Candidate **H8 (HGT + Stage Transformer + XGBoost)** and Full Research Architecture **H10**.
*   **Systematic Ablation Design (E1 – E7)**: Rigorous component ablation protocol.

### 3. [Results and Comparative Analysis](file:///d:/Rajeev_Sir/F1/experiment_2/report/results_and_comparative_analysis.md)
*   **Master Benchmark Table**: Complete results matrix comparing all 19 models across RMSE, MAE, $R^2$, Pearson $r$, and MAPE.
*   **Category Performance Breakdown**: Comparative analysis across linear models, tree-based models, pure GNNs, deep neural networks, and hybrid ensembles.
*   **Ablation Study Analysis**: Evidence demonstrating that the H8 hybrid model achieves a **32.7% reduction in RMSE** over standalone XGBoost.
*   **Phenological Dynamics**: Transformer self-attention weights confirming Anthesis and Grain Filling as primary yield determinants.
*   **Feature Importance Ranking**: Relative contribution of the top 15 phenotypic and environmental predictors.
*   **Publication Figures (300 DPI)**: Directory mapping to all generated high-resolution figures.

---

## 📊 Summary of Top-Performing Architectures

| Architecture | Model Description | Test RMSE ↓ | Test MAE ↓ | Test $R^2$ ↑ | Pearson $r$ ↑ | Test MAPE (%) ↓ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **A6** | Deep MLP (Entity Embeddings & Group Encoders) | **0.2547** | **0.1911** | **0.9778** | **0.9889** | **5.12%** |
| **H8** | **HGT + Stage Transformer + XGBoost (Primary)** | **0.3012** | **0.2324** | **0.9690** | **0.9852** | **5.76%** |
| **H4** | HGT + XGBoost | **0.3132** | **0.2383** | **0.9664** | **0.9838** | **5.94%** |
| **H10** | Multi-Graph + Stage Transformer + XGBoost | **0.3133** | **0.2411** | **0.9664** | **0.9839** | **6.04%** |
| **A2** | Random Forest Regressor | **0.3832** | **0.2647** | **0.9498** | **0.9756** | **6.21%** |
| **A3** | XGBoost Regressor Baseline | **0.4477** | **0.3432** | **0.9314** | **0.9663** | **8.73%** |

---

## 📁 Source Code and Artifacts Index

- **Pipeline Runner**: [`run_experiment_2.py`](file:///d:/Rajeev_Sir/F1/experiment_2/run_experiment_2.py)
- **Source Modules**: [`experiment_2/src/`](file:///d:/Rajeev_Sir/F1/experiment_2/src)
- **Results Tables**: [`experiment_2/results/tables/`](file:///d:/Rajeev_Sir/F1/experiment_2/results/tables)
- **High-Resolution Figures**: [`experiment_2/results/figures/`](file:///d:/Rajeev_Sir/F1/experiment_2/results/figures)
- **Prediction Arrays**: [`experiment_2/results/predictions/`](file:///d:/Rajeev_Sir/F1/experiment_2/results/predictions)
