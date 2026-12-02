| Experiment   | Configuration         | HGT   | Transformer   | XGBoost   |     RMSE |      MAE |       R2 |
|:-------------|:----------------------|:------|:--------------|:----------|---------:|---------:|---------:|
| E1           | XGBoost Baseline      | No    | No            | Yes       | 0.447733 | 0.343215 | 0.931421 |
| E2           | HGT Alone             | Yes   | No            | No        | 0.892043 | 0.695312 | 0.727779 |
| E3           | Transformer Alone     | No    | Yes           | No        | 1.34347  | 1.06044  | 0.382548 |
| E4           | HGT + XGBoost         | Yes   | No            | Yes       | 0.313205 | 0.238264 | 0.966441 |
| E5           | HGT + Transformer     | Yes   | Yes           | No        | 1.0155   | 0.802091 | 0.647213 |
| E6           | Transformer + XGBoost | No    | Yes           | Yes       | 0.439062 | 0.34107  | 0.934052 |
| E7           | Full Model (H8)       | Yes   | Yes           | Yes       | 0.301203 | 0.232354 | 0.968964 |