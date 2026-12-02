# Comprehensive Methodology and Architecture Documentation

## 1. System Architecture Hierarchy

The GRYLD prediction system is organized into a multi-tiered architecture hierarchy spanning 19 distinct model configurations across statistical, linear, gradient-boosted, deep neural, graph-based, and multi-modal hybrid paradigms:

```text
                               GRYLD PREDICTION HIERARCHY
                                           │
         ┌─────────────────────────────────┴─────────────────────────────────┐
         ↓                                                                   ↓
TRADITIONAL & STATISTICAL ML                                       DEEP NEURAL & GRAPH SUITE
         │                                                                   │
  ┌──────┴──────┬─────────────┐                              ┌───────────────┴───────────────┐
  ↓             ↓             ↓                              ↓                               ↓
Statistical   Linear      Ensemble ML                   Deep Learning                   Graph Neural
Baselines     Models     (RF, XGBoost,                 (Deep MLP A6,                      Networks
(A0 Mean,   (A1 OLS,       CatBoost,                   Stage Growth                    (G1 GCN, G2 SAGE,
  Median)     Ridge,       LightGBM)                   Transformer)                     G3 GAT, G4 HGT)
            ElasticNet)                                      │                               │
                                                             └───────────────┬───────────────┘
                                                                             ↓
                                                                   HYBRID ARCHITECTURES
                                                                             │
                                              ┌──────────────────────────────┼──────────────────────────────┐
                                              ↓                              ↓                              ↓
                                         GNN + XGBoost               GNN + Transformer             Multi-Graph Hybrids
                                         (H2 GAT+XGB,                  (H5 GAT+Trans,                 (H9 Multi-GNN,
                                         H3 SAGE+XGB,                   H6 HGT+Trans,                 H10 Full Multi-
                                         H4 HGT+XGB)                 H7 GAT+Trans+XGB,               Graph+Trans+XGB)
                                                                     H8 HGT+Trans+XGB)*
                                                                  *(Primary Candidate)
```

---

## 2. Baseline Architectures (A0 – A6)

### 2.1 Statistical Baseline (Architecture A0)
Establishes the minimum benchmark to ensure models learn meaningful non-trivial relationships:
- **Mean Predictor**: $\hat{y}_i = \bar{y}_{\text{train}} = \frac{1}{N}\sum_{j=1}^N y_j$
- **Median Predictor**: $\hat{y}_i = \text{Median}(y_{\text{train}})$

### 2.2 Linear Models (Architecture A1)
Quantifies the proportion of yield variance attributable strictly to linear additive relationships:
- **Ordinary Least Squares (OLS)**: $\hat{y} = \mathbf{w}^T \mathbf{x} + b$, minimizing $\sum_i (y_i - \hat{y}_i)^2$
- **Ridge Regression**: Adds an $L_2$ Tikhonov regularization penalty:
  $$\mathcal{L}_{\text{Ridge}} = \frac{1}{N} \sum_{i=1}^N (y_i - \mathbf{w}^T \mathbf{x}_i - b)^2 + \alpha \|\mathbf{w}\|_2^2$$
- **ElasticNet Regression**: Combines $L_1$ and $L_2$ penalties:
  $$\mathcal{L}_{\text{ElasticNet}} = \frac{1}{N} \sum_{i=1}^N (y_i - \mathbf{w}^T \mathbf{x}_i - b)^2 + \lambda \left( \rho \|\mathbf{w}\|_1 + \frac{1-\rho}{2} \|\mathbf{w}\|_2^2 \right)$$

### 2.3 Traditional Ensemble Machine Learning (Architectures A2 – A5)
Nonlinear tabular algorithms capable of capturing complex higher-order threshold interactions:
- **Random Forest (A2)**: Bagging ensemble of 100 deep regression trees with max depth 16:
  $$\hat{y}_i = \frac{1}{B} \sum_{b=1}^B T_b(\mathbf{x}_i)$$
- **XGBoost (A3)**: Second-order gradient-boosted decision tree algorithm optimizing:
  $$\mathcal{L}^{(t)} \approx \sum_{i=1}^N \left[ g_i f_t(\mathbf{x}_i) + \frac{1}{2} h_i f_t^2(\mathbf{x}_i) \right] + \Omega(f_t)$$
  where $g_i = \partial_{\hat{y}^{(t-1)}} l(y_i, \hat{y}^{(t-1)})$ and $h_i = \partial^2_{\hat{y}^{(t-1)}} l(y_i, \hat{y}^{(t-1)})$.
  *Hyperparameters*: $N_{\text{trees}} = 250$, $\eta = 0.05$, $\text{max\_depth} = 8$, $\text{subsample} = 0.8$, $\text{colsample} = 0.8$.
- **CatBoost (A4)**: Gradient boosting with symmetric decision trees and target statistics encoding.
- **LightGBM (A5)**: Leaf-wise tree growth with Gradient-based One-Side Sampling (GOSS).

---

## 3. Deep Learning & Stage-Aware Growth Transformer

### 3.1 Deep MLP with Group Feature Encoders (Architecture A6)
Rather than flattening all features into an unstructured vector, A6 employs dedicated sub-encoders:

```text
   Environment (6)  ──→ [Linear(6, 32)   + BN + ReLU] ──┐
   Phenology (4)    ──→ [Linear(4, 32)   + BN + ReLU] ──┤
   Plant Height (1) ──→ [Linear(1, 16)   + BN + ReLU] ──┤
   Grain TGW (1)    ──→ [Linear(1, 16)   + BN + ReLU] ──┤
   NDVI (5)         ──→ [Linear(5, 32)   + BN + ReLU] ──┼→ [Concat: 224-dim] ──→ [Dense 128]
   Canopy Temp (4)  ──→ [Linear(4, 32)   + BN + ReLU] ──┤                             │
   Env Code         ──→ [Embedding(24, 32)]           ──┤                             ↓
   Genotype Code    ──→ [Embedding(520, 32)]          ──┤                      [Dense 256 + BN + Dropout(0.2)]
   Stage Code       ──→ [Embedding(6, 16)]            ──┘                             │
                                                                                      ↓
                                                                               [Dense 128 + BN + Dropout(0.2)]
                                                                                      │
                                                                                      ↓
                                                                               [Dense 64 + BN + ReLU]
                                                                                      │
                                                                                      ↓
                                                                               [Linear 1] ──→ GRYLD
```

### 3.2 Stage-Aware Growth Transformer
Captures the sequential physiological state transitions across crop ontogeny ($GC \to H \to A \to GF \to M$):
1. **Tokenization**: For each observation, 5 stage tokens are constructed:
   $$\mathbf{s}_1 = [\text{NDVI}_{\text{GC}}, 0.0], \quad \mathbf{s}_2 = [\text{NDVI}_{\text{H}}, \text{CT}_{\text{H}}], \quad \mathbf{s}_3 = [\text{NDVI}_{\text{A}}, \text{CT}_{\text{A}}]$$
   $$\mathbf{s}_4 = [\text{NDVI}_{\text{GF}}, \text{CT}_{\text{GF}}], \quad \mathbf{s}_5 = [\text{NDVI}_{\text{M}}, \text{CT}_{\text{M}}]$$
2. **Positional Encoding**: Learnable vectors $\mathbf{P} \in \mathbb{R}^{5 \times d_{\text{model}}}$ are added to token embeddings:
   $$\mathbf{Z}^{(0)} = \mathbf{S} \mathbf{W}_{\text{in}} + \mathbf{P}$$
3. **Multi-Head Self-Attention (MHSA)**:
   $$\text{Attention}(\mathbf{Q}, \mathbf{K}, \mathbf{V}) = \text{softmax}\left(\frac{\mathbf{Q}\mathbf{K}^T}{\sqrt{d_k}}\right) \mathbf{V}$$
4. **Attentive Pooling**: Computes normalized stage importance weights $\alpha_k$:
   $$\alpha = \text{softmax}(\mathbf{Z}^{(L)} \mathbf{w}_{\text{attn}}), \quad \mathbf{h}_{\text{stage}} = \sum_{k=1}^5 \alpha_k \mathbf{z}_k^{(L)}$$

---

## 4. Graph Construction Paradigms

```text
  [PARADIGM 1: k-NN SIMILARITY GRAPH]       [PARADIGM 2: HETEROGENEOUS GxE BIPARTITE GRAPH]
           (Homogeneous Nodes)                               (Multi-Entity Nodes)
                Node i                                         Genotype Node (g_i)
               /  |   \                                            │ (edge_attr: traits & weather)
              /   |    \ (k=5 edges)                               ↓
         Node j Node k Node l                              Environment Node (e_j)
```

1. **$k$-NN Observation Similarity Graph (Designs 1 & 2)**:
   - **Nodes $\mathcal{V}$**: Each field record is a node ($N = 67,600$).
   - **Edges $\mathcal{E}$**: Connects top-$k$ nearest neighbors ($k=5$, $|\mathcal{E}| = 338,000$) computed via Euclidean distance in normalized feature space.

2. **Bipartite Heterogeneous Genotype–Environment Graph (Design 3)**:
   - **Genotype Nodes $\mathcal{V}_G$**: 520 nodes initialized with mean genotype trait profiles.
   - **Environment Nodes $\mathcal{V}_E$**: 24 nodes initialized with mean environmental weather profiles.
   - **Edges $\mathcal{E}_{G \to E}$ and $\mathcal{E}_{E \to G}$**: 67,600 bidirectional trial evaluation edges carrying detailed observation edge attributes.

3. **Multi-Graph System (Design 4)**:
   - Combines $k$-NN structural spatial smoothing with Bipartite GxE relational message passing.

---

## 5. Graph Neural Network Architectures (G1 – G4)

### 5.1 Graph Convolutional Network (G1: GCN)
Computes spectral neighborhood aggregation with residual skip connections:
$$\mathbf{H}^{(l+1)} = \sigma \left( \mathbf{\tilde{D}}^{-\frac{1}{2}} \mathbf{\tilde{A}} \mathbf{\tilde{D}}^{-\frac{1}{2}} \mathbf{H}^{(l)} \mathbf{W}^{(l)} \right) + \mathbf{H}^{(l)}$$

### 5.2 GraphSAGE (G2: SAGEConv)
Employs inductive mean feature aggregation:
$$\mathbf{h}_v^{(l+1)} = \sigma \left( \mathbf{W}^{(l)} \cdot \left[ \mathbf{h}_v^{(l)} \,\|\, \frac{1}{|\mathcal{N}(v)|} \sum_{u \in \mathcal{N}(v)} \mathbf{h}_u^{(l)} \right] \right)$$

### 5.3 Graph Attention Network (G3: GAT)
Computes multi-head attention coefficients $\alpha_{vu}$ between connected observations:
$$\alpha_{vu} = \frac{\exp\left(\text{LeakyReLU}\left(\mathbf{a}^T [\mathbf{W}\mathbf{h}_v \,\|\, \mathbf{W}\mathbf{h}_u]\right)\right)}{\sum_{k \in \mathcal{N}(v)} \exp\left(\text{LeakyReLU}\left(\mathbf{a}^T [\mathbf{W}\mathbf{h}_v \,\|\, \mathbf{W}\mathbf{h}_k]\right)\right)}$$
$$\mathbf{h}_v^{(l+1)} = \bigparallel_{k=1}^K \sigma \left( \sum_{u \in \mathcal{N}(v)} \alpha_{vu}^k \mathbf{W}^k \mathbf{h}_u^{(l)} \right)$$

### 5.4 Heterogeneous Graph Transformer (G4: HGT)
Performs parameterized message passing across distinct entity types (`genotype` $\leftrightarrow$ `environment`):
$$\mathbf{h}_e^{(l+1)} = \text{HeteroConv}\left( \{ (\text{genotype}, \text{evaluated\_in}, \text{environment}): \text{SAGEConv} \}, \text{aggr}='sum' \right)$$
Edge representations are constructed by concatenating source node embedding, destination node embedding, and raw edge attributes:
$$\mathbf{z}_{ij} = [\mathbf{h}_{G_i} \,\|\, \mathbf{h}_{E_j} \,\|\, \mathbf{e}_{ij}]$$

---

## 6. Multi-Modal Hybrid Frameworks (H1 – H10)

| Hybrid ID | Model Name | Structural Graph Source | Temporal / Feature Encoder | Predictor Head | Architectural Role |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **H1** | GNN + MLP | GraphSAGE ($k$-NN) | Group Feature Encoder | MLP Head | Baseline Graph + Feature Fusion |
| **H2** | GAT + XGBoost | Multi-Head GAT ($k$-NN) | Raw Feature Vector | XGBoost | Attentive Relational + Tree Head |
| **H3** | GraphSAGE + XGBoost | GraphSAGE ($k$-NN) | Raw Feature Vector | XGBoost | Inductive Relational + Tree Head |
| **H4** | HGT + XGBoost | Bipartite GxE HGT | Raw Feature Vector | XGBoost | Bipartite GxE Relational + Tree Head |
| **H5** | GAT + Transformer | Multi-Head GAT ($k$-NN) | Stage Growth Transformer | Neural Head | Relational + Temporal Deep Network |
| **H6** | HGT + Transformer | Bipartite GxE HGT | Stage Growth Transformer | Neural Head | Bipartite GxE + Temporal Deep Network |
| **H7** | GAT + Trans + XGBoost | Multi-Head GAT ($k$-NN) | Stage Growth Transformer | XGBoost | Attentive Relational + Temporal + Tree |
| **H8** | **HGT + Trans + XGBoost** | **Bipartite GxE HGT** | **Stage Growth Transformer** | **XGBoost** | **PRIMARY RESEARCH CANDIDATE** |
| **H9** | Multi-Graph GNN | Multi-Graph (GxE + $k$-NN) | Group Feature Encoder | Neural Head | Multi-Relational Pure Neural Network |
| **H10**| **Multi-Graph + Trans + XGB**| **Multi-Graph (GxE + $k$-NN)** | **Stage Growth Transformer** | **XGBoost** | **FULL RESEARCH ARCHITECTURE** |

---

## 7. Systematic Ablation Protocol (Experiments E1 – E7)

To prove that each sub-component is scientifically necessary, a rigorous 7-step ablation matrix was executed:

$$\text{Ablation Formula}: \quad \text{Configuration} = \mathcal{F}(\text{HGT}, \text{Stage Transformer}, \text{XGBoost Head})$$

```text
  E1: [      XGBoost Alone      ] ──→ Baseline Tabular Performance
  E2: [        HGT Alone        ] ──→ Bipartite Graph Capability Alone
  E3: [    Transformer Alone    ] ──→ Temporal Growth Dynamics Alone
  E4: [      HGT + XGBoost      ] ──→ Relational Structuring Gain
  E5: [    HGT + Transformer    ] ──→ Pure Neural Multi-Modal Integration
  E6: [   Transformer + XGBoost ] ──→ Temporal + Tabular Boosting Gain
  E7: [ HGT + Transformer + XGB ] ──→ Complete Synergistic System (H8)
```
