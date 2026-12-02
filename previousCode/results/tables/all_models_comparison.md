| Category             | Model                                           |     RMSE |      MAE |           R2 |   Pearson_r |     MAPE |
|:---------------------|:------------------------------------------------|---------:|---------:|-------------:|------------:|---------:|
| Statistical Baseline | A0: Mean Baseline                               | 1.70973  | 1.37807  | -7.06076e-06 |    0        | 44.286   |
| Statistical Baseline | A0: Median Baseline                             | 1.719    | 1.36863  | -0.0108858   |    0        | 45.731   |
| Linear Models        | A1: Linear Regression                           | 0.991416 | 0.779484 |  0.663751    |    0.814716 | 21.2138  |
| Linear Models        | A1: Ridge                                       | 0.99142  | 0.779489 |  0.663748    |    0.814714 | 21.2136  |
| Linear Models        | A1: ElasticNet                                  | 1.02801  | 0.811715 |  0.638471    |    0.802845 | 22.734   |
| Traditional ML       | A2: Random Forest                               | 0.383233 | 0.264661 |  0.949757    |    0.975627 |  6.20639 |
| Traditional ML       | A3: XGBoost                                     | 0.447733 | 0.343215 |  0.931421    |    0.966279 |  8.72532 |
| Traditional ML       | A4: CatBoost                                    | 0.680154 | 0.526734 |  0.841742    |    0.918207 | 13.8007  |
| Traditional ML       | A5: LightGBM                                    | 0.552598 | 0.428754 |  0.895536    |    0.947546 | 11.1877  |
| Deep Learning        | A6: Deep MLP                                    | 0.254724 | 0.191135 |  0.977803    |    0.988921 |  5.12153 |
| Deep Learning        | Stage-Aware Transformer                         | 1.34347  | 1.06044  |  0.382548    |    0.618704 | 32.6436  |
| Graph Neural Network | G1: GCN                                         | 1.12053  | 0.889195 |  0.57047     |    0.767395 | 26.3659  |
| Graph Neural Network | G2: GraphSAGE                                   | 1.08933  | 0.864163 |  0.594057    |    0.783022 | 24.7584  |
| Graph Neural Network | G3: GAT (Multi-Head)                            | 1.03857  | 0.821118 |  0.631008    |    0.79786  | 23.064   |
| Graph Neural Network | G4: HGT (GxE Bipartite)                         | 0.892043 | 0.695312 |  0.727779    |    0.863081 | 17.3557  |
| Hybrid Model         | H1: GNN + MLP                                   | 0.596404 | 0.471458 |  0.878317    |    0.953093 | 13.6507  |
| Hybrid Model         | H2: GAT + XGBoost                               | 0.466279 | 0.359605 |  0.925622    |    0.963316 |  9.33484 |
| Hybrid Model         | H3: GraphSAGE + XGBoost                         | 0.477233 | 0.366335 |  0.922087    |    0.96141  |  9.41539 |
| Hybrid Model         | H4: HGT + XGBoost                               | 0.313205 | 0.238264 |  0.966441    |    0.983837 |  5.94139 |
| Hybrid Model         | H5: GAT + Transformer                           | 1.10928  | 0.874037 |  0.579046    |    0.778331 | 26.3633  |
| Hybrid Model         | H6: HGT + Transformer                           | 1.0155   | 0.802091 |  0.647213    |    0.822917 | 23.0135  |
| Hybrid Model         | H7: GAT + Transformer + XGBoost                 | 0.439062 | 0.34107  |  0.934052    |    0.967817 |  8.75702 |
| Hybrid Model         | H8: HGT + Transformer + XGBoost (Primary)       | 0.301203 | 0.232354 |  0.968964    |    0.985199 |  5.75785 |
| Hybrid Model         | H9: Multi-Graph GNN                             | 0.924568 | 0.725296 |  0.707566    |    0.849316 | 19.3382  |
| Hybrid Model         | H10: Multi-Graph + Transformer + XGBoost (Full) | 0.313284 | 0.241089 |  0.966424    |    0.983925 |  6.03649 |