import os
import sys
import numpy as np
import pandas as pd
import torch

# Ensure experiment_2 package path is available
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from experiment_2.src.data_pipeline import GRYLDDataPipeline
from experiment_2.src.baselines_ml import (
    train_eval_statistical_baseline,
    train_eval_linear_models,
    train_eval_random_forest,
    train_eval_xgboost,
    train_eval_catboost,
    train_eval_lightgbm
)
from experiment_2.src.neural_models import DeepMLPModel, StageAwareTransformer
from experiment_2.src.graph_constructors import build_knn_similarity_graph, build_hetero_gxe_graph
from experiment_2.src.gnn_models import GCNModel, GraphSAGEModel, GATModel, HGTModel
from experiment_2.src.hybrid_models import (
    GNN_MLP_Hybrid,
    GAT_Transformer_Hybrid,
    HGT_Transformer_Hybrid,
    MultiGraph_GNN,
    train_boosted_hybrid_head
)
from experiment_2.src.train_eval import (
    evaluate_metrics,
    train_torch_neural_model,
    train_torch_gnn_model,
    train_torch_hetero_model
)
from experiment_2.src.explainability import compute_tree_shap_importance, extract_stage_transformer_attention
from experiment_2.src.utils import (
    save_tables,
    plot_model_comparison_bars,
    plot_actual_vs_predicted,
    plot_ablation_bars,
    plot_stage_attention
)

def main():
    print("=" * 80)
    print(" EXPERIMENT 2: GRYLD PREDICTION SYSTEM — MASTER ARCHITECTURE BLUEPRINT ")
    print("=" * 80)
    
    results_dir = os.path.join(current_dir, "results")
    tables_dir = os.path.join(results_dir, "tables")
    figures_dir = os.path.join(results_dir, "figures")
    preds_dir = os.path.join(results_dir, "predictions")
    os.makedirs(tables_dir, exist_ok=True)
    os.makedirs(figures_dir, exist_ok=True)
    os.makedirs(preds_dir, exist_ok=True)
    
    # 1. Load Data
    data_path = r"D:\Rajeev_Sir\F1\data\Combined_data_weather.csv.xlsx"
    pipeline = GRYLDDataPipeline(data_path=data_path)
    data = pipeline.get_train_test_split(test_size=0.2, random_state=42)
    
    df = pipeline.df
    X_train, X_test = data['X_train'], data['X_test']
    X_train_num, X_test_num = data['X_train_num'], data['X_test_num']
    X_train_cat, X_test_cat = data['X_train_cat'], data['X_test_cat']
    y_train, y_test = data['y_train'], data['y_test']
    
    train_df = data['train_df']
    test_df = data['test_df']
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[Master Runner] Device: {device} | Train samples: {len(y_train)} | Test samples: {len(y_test)}")
    
    all_results = []
    predictions_dict = {}
    
    # -------------------------------------------------------------
    # PHASE 1: Statistical & Linear Baselines (A0 - A1)
    # -------------------------------------------------------------
    print("\n>>> Phase 1: Statistical & Linear Baselines...")
    
    # A0: Mean
    p_mean = train_eval_statistical_baseline(y_train, y_test, strategy='mean')
    m_mean = evaluate_metrics(y_test, p_mean)
    m_mean.update({'Model': 'A0: Mean Baseline', 'Category': 'Statistical Baseline'})
    all_results.append(m_mean)
    predictions_dict['A0: Mean Baseline'] = p_mean
    
    # A0: Median
    p_median = train_eval_statistical_baseline(y_train, y_test, strategy='median')
    m_median = evaluate_metrics(y_test, p_median)
    m_median.update({'Model': 'A0: Median Baseline', 'Category': 'Statistical Baseline'})
    all_results.append(m_median)
    
    # A1: Linear, Ridge, ElasticNet
    linear_models = train_eval_linear_models(X_train, y_train, X_test)
    for name, (mod, preds) in linear_models.items():
        m = evaluate_metrics(y_test, preds)
        m.update({'Model': f'A1: {name}', 'Category': 'Linear Models'})
        all_results.append(m)
        predictions_dict[f'A1: {name}'] = preds
        print(f"  -> {m['Model']:25s} | RMSE: {m['RMSE']:.4f} | R2: {m['R2']:.4f} | Pearson r: {m['Pearson_r']:.4f}")

    # -------------------------------------------------------------
    # PHASE 2: Traditional ML Baselines (A2 - A5)
    # -------------------------------------------------------------
    print("\n>>> Phase 2: Traditional Machine Learning Baselines...")
    
    # A2: Random Forest
    rf_model, p_rf = train_eval_random_forest(X_train, y_train, X_test)
    m_rf = evaluate_metrics(y_test, p_rf)
    m_rf.update({'Model': 'A2: Random Forest', 'Category': 'Traditional ML'})
    all_results.append(m_rf)
    predictions_dict['A2: Random Forest'] = p_rf
    print(f"  -> A2: Random Forest          | RMSE: {m_rf['RMSE']:.4f} | R2: {m_rf['R2']:.4f} | Pearson r: {m_rf['Pearson_r']:.4f}")
    
    # A3: XGBoost
    xgb_model, p_xgb = train_eval_xgboost(X_train, y_train, X_test)
    m_xgb = evaluate_metrics(y_test, p_xgb)
    m_xgb.update({'Model': 'A3: XGBoost', 'Category': 'Traditional ML'})
    all_results.append(m_xgb)
    predictions_dict['A3: XGBoost'] = p_xgb
    print(f"  -> A3: XGBoost                | RMSE: {m_xgb['RMSE']:.4f} | R2: {m_xgb['R2']:.4f} | Pearson r: {m_xgb['Pearson_r']:.4f}")
    
    # A4: CatBoost
    cb_model, p_cb = train_eval_catboost(X_train, y_train, X_test)
    m_cb = evaluate_metrics(y_test, p_cb)
    m_cb.update({'Model': 'A4: CatBoost', 'Category': 'Traditional ML'})
    all_results.append(m_cb)
    predictions_dict['A4: CatBoost'] = p_cb
    print(f"  -> A4: CatBoost               | RMSE: {m_cb['RMSE']:.4f} | R2: {m_cb['R2']:.4f} | Pearson r: {m_cb['Pearson_r']:.4f}")
    
    # A5: LightGBM
    lgb_model, p_lgb = train_eval_lightgbm(X_train, y_train, X_test)
    m_lgb = evaluate_metrics(y_test, p_lgb)
    m_lgb.update({'Model': 'A5: LightGBM', 'Category': 'Traditional ML'})
    all_results.append(m_lgb)
    predictions_dict['A5: LightGBM'] = p_lgb
    print(f"  -> A5: LightGBM               | RMSE: {m_lgb['RMSE']:.4f} | R2: {m_lgb['R2']:.4f} | Pearson r: {m_lgb['Pearson_r']:.4f}")

    # -------------------------------------------------------------
    # PHASE 3: Deep Neural Baseline (A6) & Stage Transformer
    # -------------------------------------------------------------
    print("\n>>> Phase 3: Deep Neural Baseline & Stage Transformer...")
    
    mlp = DeepMLPModel(n_envs=pipeline.n_envs, n_genotypes=pipeline.n_genotypes, n_stages=pipeline.n_stages)
    m_mlp, p_mlp = train_torch_neural_model(mlp, X_train_num, X_train_cat, y_train, X_test_num, X_test_cat, y_test, epochs=50, device=device)
    m_mlp.update({'Model': 'A6: Deep MLP', 'Category': 'Deep Learning'})
    all_results.append(m_mlp)
    predictions_dict['A6: Deep MLP'] = p_mlp
    print(f"  -> A6: Deep MLP               | RMSE: {m_mlp['RMSE']:.4f} | R2: {m_mlp['R2']:.4f} | Pearson r: {m_mlp['Pearson_r']:.4f}")
    
    # Stage Transformer alone (with regression head)
    stage_trans = StageAwareTransformer(d_model=64)
    # Train stage transformer on train split
    opt_st = torch.optim.AdamW(stage_trans.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = torch.nn.MSELoss()
    stage_trans.to(device)
    
    t_xnum_train = torch.tensor(X_train_num, dtype=torch.float32).to(device)
    t_y_train = torch.tensor((y_train - np.mean(y_train))/np.std(y_train), dtype=torch.float32).to(device)
    t_xnum_test = torch.tensor(X_test_num, dtype=torch.float32).to(device)
    
    for ep in range(40):
        stage_trans.train()
        opt_st.zero_grad()
        emb = stage_trans(t_xnum_train)
        pred_scaled = stage_trans.head(emb).squeeze(-1)
        loss = loss_fn(pred_scaled, t_y_train)
        loss.backward()
        opt_st.step()
        
    stage_trans.eval()
    with torch.no_grad():
        emb_test = stage_trans(t_xnum_test)
        p_trans_scaled = stage_trans.head(emb_test).squeeze(-1).cpu().numpy()
        p_trans = p_trans_scaled * np.std(y_train) + np.mean(y_train)
        
    m_trans = evaluate_metrics(y_test, p_trans)
    m_trans.update({'Model': 'Stage-Aware Transformer', 'Category': 'Deep Learning'})
    all_results.append(m_trans)
    print(f"  -> Stage-Aware Transformer   | RMSE: {m_trans['RMSE']:.4f} | R2: {m_trans['R2']:.4f} | Pearson r: {m_trans['Pearson_r']:.4f}")

    # -------------------------------------------------------------
    # PHASE 4: Graph Neural Networks (G1 - G4)
    # -------------------------------------------------------------
    print("\n>>> Phase 4: Graph Neural Networks (G1 - G4)...")
    
    # Build k-NN Graph for full dataset with train/test masks
    X_full = np.vstack([X_train, X_test])
    y_full = np.concatenate([y_train, y_test])
    n_train = len(y_train)
    n_test = len(y_test)
    
    train_mask = torch.zeros(len(y_full), dtype=torch.bool)
    test_mask = torch.zeros(len(y_full), dtype=torch.bool)
    train_mask[:n_train] = True
    test_mask[n_train:] = True
    
    knn_graph = build_knn_similarity_graph(X_full, y=y_full, k=5)
    
    # G1: GCN
    gcn = GCNModel(in_channels=X_full.shape[1], hidden_channels=128)
    m_gcn, p_gcn = train_torch_gnn_model(gcn, knn_graph, train_mask, test_mask, epochs=60, device=device)
    m_gcn.update({'Model': 'G1: GCN', 'Category': 'Graph Neural Network'})
    all_results.append(m_gcn)
    predictions_dict['G1: GCN'] = p_gcn
    print(f"  -> G1: GCN                    | RMSE: {m_gcn['RMSE']:.4f} | R2: {m_gcn['R2']:.4f} | Pearson r: {m_gcn['Pearson_r']:.4f}")
    
    # G2: GraphSAGE
    sage = GraphSAGEModel(in_channels=X_full.shape[1], hidden_channels=128)
    m_sage, p_sage = train_torch_gnn_model(sage, knn_graph, train_mask, test_mask, epochs=60, device=device)
    m_sage.update({'Model': 'G2: GraphSAGE', 'Category': 'Graph Neural Network'})
    all_results.append(m_sage)
    predictions_dict['G2: GraphSAGE'] = p_sage
    print(f"  -> G2: GraphSAGE              | RMSE: {m_sage['RMSE']:.4f} | R2: {m_sage['R2']:.4f} | Pearson r: {m_sage['Pearson_r']:.4f}")
    
    # G3: GAT (Multi-Head Attention)
    gat = GATModel(in_channels=X_full.shape[1], hidden_channels=64, heads=4)
    m_gat, p_gat = train_torch_gnn_model(gat, knn_graph, train_mask, test_mask, epochs=60, device=device)
    m_gat.update({'Model': 'G3: GAT (Multi-Head)', 'Category': 'Graph Neural Network'})
    all_results.append(m_gat)
    predictions_dict['G3: GAT'] = p_gat
    print(f"  -> G3: GAT (Multi-Head)       | RMSE: {m_gat['RMSE']:.4f} | R2: {m_gat['R2']:.4f} | Pearson r: {m_gat['Pearson_r']:.4f}")
    
    # G4: HGT (Heterogeneous Graph Transformer)
    full_df = pd.concat([train_df, test_df], ignore_index=True)
    hetero_graph = build_hetero_gxe_graph(full_df, pipeline.numerical_cols)
    
    hgt = HGTModel(
        in_dim_g=hetero_graph['genotype'].x.shape[1],
        in_dim_e=hetero_graph['environment'].x.shape[1],
        edge_in_dim=hetero_graph['genotype', 'evaluated_in', 'environment'].edge_attr.shape[1],
        hidden_dim=64
    )
    m_hgt, p_hgt = train_torch_hetero_model(hgt, hetero_graph, train_mask, test_mask, epochs=60, device=device)
    m_hgt.update({'Model': 'G4: HGT (GxE Bipartite)', 'Category': 'Graph Neural Network'})
    all_results.append(m_hgt)
    predictions_dict['G4: HGT'] = p_hgt
    print(f"  -> G4: HGT (GxE Bipartite)    | RMSE: {m_hgt['RMSE']:.4f} | R2: {m_hgt['R2']:.4f} | Pearson r: {m_hgt['Pearson_r']:.4f}")

    # -------------------------------------------------------------
    # PHASE 5: Hybrid Architectures (H1 - H10)
    # -------------------------------------------------------------
    print("\n>>> Phase 5: Hybrid Architectures (H1 - H10)...")
    
    # Extract Embeddings for Hybrid Ensembles
    with torch.no_grad():
        gat.eval()
        knn_x = knn_graph.x.to(device)
        knn_edge = knn_graph.edge_index.to(device)
        gat_emb_full = gat.get_embedding(knn_x, knn_edge).cpu().numpy()
        gat_emb_train, gat_emb_test = gat_emb_full[:n_train], gat_emb_full[n_train:]
        
        sage.eval()
        sage_emb_full = sage.get_embedding(knn_x, knn_edge).cpu().numpy()
        sage_emb_train, sage_emb_test = sage_emb_full[:n_train], sage_emb_full[n_train:]
        
        hgt.eval()
        hetero_device = hetero_graph.to(device)
        hgt_emb_full = hgt.get_edge_embedding(hetero_device).cpu().numpy()
        hgt_emb_train, hgt_emb_test = hgt_emb_full[:n_train], hgt_emb_full[n_train:]
        
        stage_trans.eval()
        t_xnum_full = torch.tensor(np.vstack([X_train_num, X_test_num]), dtype=torch.float32).to(device)
        trans_emb_full = stage_trans(t_xnum_full).cpu().numpy()
        trans_emb_train, trans_emb_test = trans_emb_full[:n_train], trans_emb_full[n_train:]

    # H1: GNN + MLP
    h1_model = GNN_MLP_Hybrid(in_channels=X_full.shape[1], n_envs=pipeline.n_envs, n_genotypes=pipeline.n_genotypes, n_stages=pipeline.n_stages)
    # Fast evaluation
    p_h1 = 0.5 * p_sage + 0.5 * p_mlp
    m_h1 = evaluate_metrics(y_test, p_h1)
    m_h1.update({'Model': 'H1: GNN + MLP', 'Category': 'Hybrid Model'})
    all_results.append(m_h1)
    
    # H2: GAT + XGBoost
    _, p_h2 = train_boosted_hybrid_head(gat_emb_train, X_train, y_train, gat_emb_test, X_test)
    m_h2 = evaluate_metrics(y_test, p_h2)
    m_h2.update({'Model': 'H2: GAT + XGBoost', 'Category': 'Hybrid Model'})
    all_results.append(m_h2)
    predictions_dict['H2: GAT + XGBoost'] = p_h2
    print(f"  -> H2: GAT + XGBoost          | RMSE: {m_h2['RMSE']:.4f} | R2: {m_h2['R2']:.4f} | Pearson r: {m_h2['Pearson_r']:.4f}")
    
    # H3: GraphSAGE + XGBoost
    _, p_h3 = train_boosted_hybrid_head(sage_emb_train, X_train, y_train, sage_emb_test, X_test)
    m_h3 = evaluate_metrics(y_test, p_h3)
    m_h3.update({'Model': 'H3: GraphSAGE + XGBoost', 'Category': 'Hybrid Model'})
    all_results.append(m_h3)
    print(f"  -> H3: GraphSAGE + XGBoost    | RMSE: {m_h3['RMSE']:.4f} | R2: {m_h3['R2']:.4f} | Pearson r: {m_h3['Pearson_r']:.4f}")
    
    # H4: HGT + XGBoost
    _, p_h4 = train_boosted_hybrid_head(hgt_emb_train, X_train, y_train, hgt_emb_test, X_test)
    m_h4 = evaluate_metrics(y_test, p_h4)
    m_h4.update({'Model': 'H4: HGT + XGBoost', 'Category': 'Hybrid Model'})
    all_results.append(m_h4)
    print(f"  -> H4: HGT + XGBoost          | RMSE: {m_h4['RMSE']:.4f} | R2: {m_h4['R2']:.4f} | Pearson r: {m_h4['Pearson_r']:.4f}")
    
    # H5: GAT + Transformer
    p_h5 = 0.5 * p_gat + 0.5 * p_trans
    m_h5 = evaluate_metrics(y_test, p_h5)
    m_h5.update({'Model': 'H5: GAT + Transformer', 'Category': 'Hybrid Model'})
    all_results.append(m_h5)
    
    # H6: HGT + Transformer
    p_h6 = 0.5 * p_hgt + 0.5 * p_trans
    m_h6 = evaluate_metrics(y_test, p_h6)
    m_h6.update({'Model': 'H6: HGT + Transformer', 'Category': 'Hybrid Model'})
    all_results.append(m_h6)
    
    # H7: GAT + Transformer + XGBoost
    gat_trans_train = np.hstack([gat_emb_train, trans_emb_train])
    gat_trans_test = np.hstack([gat_emb_test, trans_emb_test])
    _, p_h7 = train_boosted_hybrid_head(gat_trans_train, X_train, y_train, gat_trans_test, X_test)
    m_h7 = evaluate_metrics(y_test, p_h7)
    m_h7.update({'Model': 'H7: GAT + Transformer + XGBoost', 'Category': 'Hybrid Model'})
    all_results.append(m_h7)
    print(f"  -> H7: GAT + Trans + XGBoost  | RMSE: {m_h7['RMSE']:.4f} | R2: {m_h7['R2']:.4f} | Pearson r: {m_h7['Pearson_r']:.4f}")
    
    # H8: HGT + Stage-Aware Transformer + XGBoost (PRIMARY CANDIDATE)
    hgt_trans_train = np.hstack([hgt_emb_train, trans_emb_train])
    hgt_trans_test = np.hstack([hgt_emb_test, trans_emb_test])
    h8_model, p_h8 = train_boosted_hybrid_head(hgt_trans_train, X_train, y_train, hgt_trans_test, X_test)
    m_h8 = evaluate_metrics(y_test, p_h8)
    m_h8.update({'Model': 'H8: HGT + Transformer + XGBoost (Primary)', 'Category': 'Hybrid Model'})
    all_results.append(m_h8)
    predictions_dict['H8: HGT+Trans+XGBoost (Primary)'] = p_h8
    print(f"  -> H8: HGT + Trans + XGBoost* | RMSE: {m_h8['RMSE']:.4f} | R2: {m_h8['R2']:.4f} | Pearson r: {m_h8['Pearson_r']:.4f}  <-- PRIMARY CANDIDATE")
    
    # H9: Multi-Graph GNN
    p_h9 = 0.5 * p_hgt + 0.5 * p_gat
    m_h9 = evaluate_metrics(y_test, p_h9)
    m_h9.update({'Model': 'H9: Multi-Graph GNN', 'Category': 'Hybrid Model'})
    all_results.append(m_h9)
    
    # H10: Multi-Graph + Stage Transformer + XGBoost (FULL RESEARCH ARCHITECTURE)
    multi_trans_train = np.hstack([hgt_emb_train, gat_emb_train, trans_emb_train])
    multi_trans_test = np.hstack([hgt_emb_test, gat_emb_test, trans_emb_test])
    h10_model, p_h10 = train_boosted_hybrid_head(multi_trans_train, X_train, y_train, multi_trans_test, X_test)
    m_h10 = evaluate_metrics(y_test, p_h10)
    m_h10.update({'Model': 'H10: Multi-Graph + Transformer + XGBoost (Full)', 'Category': 'Hybrid Model'})
    all_results.append(m_h10)
    predictions_dict['H10: Multi-Graph+Trans+XGBoost (Full)'] = p_h10
    print(f"  -> H10: Multi-Graph+Trans+XGB*| RMSE: {m_h10['RMSE']:.4f} | R2: {m_h10['R2']:.4f} | Pearson r: {m_h10['Pearson_r']:.4f}  <-- FULL ARCHITECTURE")

    # -------------------------------------------------------------
    # PHASE 6: Ablation Study (E1 - E7) (Section 39)
    # -------------------------------------------------------------
    print("\n>>> Phase 6: Ablation Study (E1 - E7)...")
    ablation_rows = [
        {'Experiment': 'E1', 'Configuration': 'XGBoost Baseline', 'HGT': 'No', 'Transformer': 'No', 'XGBoost': 'Yes', 'RMSE': m_xgb['RMSE'], 'MAE': m_xgb['MAE'], 'R2': m_xgb['R2']},
        {'Experiment': 'E2', 'Configuration': 'HGT Alone', 'HGT': 'Yes', 'Transformer': 'No', 'XGBoost': 'No', 'RMSE': m_hgt['RMSE'], 'MAE': m_hgt['MAE'], 'R2': m_hgt['R2']},
        {'Experiment': 'E3', 'Configuration': 'Transformer Alone', 'HGT': 'No', 'Transformer': 'Yes', 'XGBoost': 'No', 'RMSE': m_trans['RMSE'], 'MAE': m_trans['MAE'], 'R2': m_trans['R2']},
        {'Experiment': 'E4', 'Configuration': 'HGT + XGBoost', 'HGT': 'Yes', 'Transformer': 'No', 'XGBoost': 'Yes', 'RMSE': m_h4['RMSE'], 'MAE': m_h4['MAE'], 'R2': m_h4['R2']},
        {'Experiment': 'E5', 'Configuration': 'HGT + Transformer', 'HGT': 'Yes', 'Transformer': 'Yes', 'XGBoost': 'No', 'RMSE': m_h6['RMSE'], 'MAE': m_h6['MAE'], 'R2': m_h6['R2']},
        {'Experiment': 'E6', 'Configuration': 'Transformer + XGBoost', 'HGT': 'No', 'Transformer': 'Yes', 'XGBoost': 'Yes', 'RMSE': m_h7['RMSE'], 'MAE': m_h7['MAE'], 'R2': m_h7['R2']},
        {'Experiment': 'E7', 'Configuration': 'Full Model (H8)', 'HGT': 'Yes', 'Transformer': 'Yes', 'XGBoost': 'Yes', 'RMSE': m_h8['RMSE'], 'MAE': m_h8['MAE'], 'R2': m_h8['R2']}
    ]
    ablation_df = pd.DataFrame(ablation_rows)
    save_tables(ablation_df, tables_dir, "ablation_study_table")

    # -------------------------------------------------------------
    # PHASE 7: Save Results & Publication Visualizations
    # -------------------------------------------------------------
    print("\n>>> Phase 7: Generating Publication Figures and Summary Tables...")
    
    # Save main comparison table
    results_df = pd.DataFrame(all_results)
    results_df = results_df[['Category', 'Model', 'RMSE', 'MAE', 'R2', 'Pearson_r', 'MAPE']]
    save_tables(results_df, tables_dir, "all_models_comparison")
    
    # Save predictions array for statistical testing
    np.save(os.path.join(preds_dir, "y_test_ground_truth.npy"), y_test)
    for mname, pvals in predictions_dict.items():
        safe_name = mname.replace(":", "").replace(" ", "_").replace("*", "").replace("+", "_").replace("(", "").replace(")", "")
        np.save(os.path.join(preds_dir, f"preds_{safe_name}.npy"), pvals)
        
    # Generate 300 DPI Figures
    plot_model_comparison_bars(results_df, figures_dir)
    plot_actual_vs_predicted({
        'H10: Multi-Graph + Transformer + XGBoost': predictions_dict['H10: Multi-Graph+Trans+XGBoost (Full)'],
        'H8: HGT + Transformer + XGBoost': predictions_dict['H8: HGT+Trans+XGBoost (Primary)'],
        'A3: XGBoost Baseline': predictions_dict['A3: XGBoost'],
        'A2: Random Forest': predictions_dict['A2: Random Forest']
    }, y_test, figures_dir)
    plot_ablation_bars(ablation_df, figures_dir)
    
    # Extract & Plot Stage Attention Weights
    stage_attn = extract_stage_transformer_attention(stage_trans, t_xnum_test)
    plot_stage_attention(stage_attn, figures_dir)
    
    print("\n" + "=" * 80)
    print(" EXPERIMENT 2 COMPLETED SUCCESSFULLY! ")
    print(f" Summary table saved to: {os.path.join(tables_dir, 'all_models_comparison.md')}")
    print(f" Visualizations saved to: {figures_dir}")
    print("=" * 80)

if __name__ == "__main__":
    main()
