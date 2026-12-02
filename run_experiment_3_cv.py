import os
import sys
import argparse
import numpy as np
import pandas as pd
import torch

# Ensure both workspace root and experiment_3 directories are in sys.path
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, ".."))
for p in (project_root, current_dir):
    if p not in sys.path:
        sys.path.insert(0, p)

try:
    from experiment_3.src.data_pipeline import GRYLDDataPipeline
    from experiment_3.src.graph_constructors import build_knn_similarity_graph, build_hetero_gxe_graph
    from experiment_3.src.models import (
        StageAwareTransformer,
        GATModel,
        HGTModel,
        MultiGraph_GNN,
        train_catboost_with_loss,
        train_lightgbm_with_loss,
        train_xgboost_with_loss,
        train_hybrid_xgboost_head
    )
    from experiment_3.src.train_eval import (
        evaluate_metrics,
        train_stage_transformer_with_history,
        train_gat_with_history,
        train_hgt_with_history
    )
    from experiment_3.src.utils import (
        save_cv_metrics_summary,
        save_cv_oof_predictions,
        plot_cv_model_comparison_bars,
        plot_actual_vs_predicted_grid
    )
except ImportError:
    from src.data_pipeline import GRYLDDataPipeline
    from src.graph_constructors import build_knn_similarity_graph, build_hetero_gxe_graph
    from src.models import (
        StageAwareTransformer,
        GATModel,
        HGTModel,
        MultiGraph_GNN,
        train_catboost_with_loss,
        train_lightgbm_with_loss,
        train_xgboost_with_loss,
        train_hybrid_xgboost_head
    )
    from src.train_eval import (
        evaluate_metrics,
        train_stage_transformer_with_history,
        train_gat_with_history,
        train_hgt_with_history
    )
    from src.utils import (
        save_cv_metrics_summary,
        save_cv_oof_predictions,
        plot_cv_model_comparison_bars,
        plot_actual_vs_predicted_grid
    )

MODEL_NAMES = [
    'Transformer',
    'G3: GAT',
    'G4: HGT',
    'H9: GNN',
    'A4: CatBoost',
    'A5: LightGBM',
    'A3: XGBoost',
    'H7: GAT + Transformer + XGBoost',
    'H10: GNN + Transformer + XGBoost',
    'H8: HGT + Transformer + XGBoost'
]

MODEL_CATEGORIES = {
    'Transformer': 'Deep Learning',
    'G3: GAT': 'Graph Neural Network',
    'G4: HGT': 'Graph Neural Network',
    'H9: GNN': 'Hybrid Model',
    'A4: CatBoost': 'Traditional ML',
    'A5: LightGBM': 'Traditional ML',
    'A3: XGBoost': 'Traditional ML',
    'H7: GAT + Transformer + XGBoost': 'Hybrid Model',
    'H10: GNN + Transformer + XGBoost': 'Hybrid Model',
    'H8: HGT + Transformer + XGBoost': 'Hybrid Model'
}

def parse_args():
    parser = argparse.ArgumentParser(description="Experiment 3: 5-Fold Cross-Validation for Selected 10 Models")
    parser.add_argument("--data_path", type=str, default=None, help="Relative or absolute path to dataset excel file")
    parser.add_argument("--n_splits", type=int, default=5, help="Number of folds (default: 5)")
    parser.add_argument("--epochs_trans", type=int, default=60, help="Epochs for Stage-Aware Transformer (default: 60)")
    parser.add_argument("--epochs_gnn", type=int, default=80, help="Epochs for GAT and HGT (default: 80)")
    parser.add_argument("--trees", type=int, default=250, help="Trees/iterations for CatBoost, LightGBM, XGBoost, Hybrids (default: 250)")
    parser.add_argument("--quick_test", action="store_true", help="Run fast sanity check with 2 folds and minimal iterations")
    return parser.parse_args()

def main():
    args = parse_args()

    if args.quick_test:
        print("\n[INFO] --quick_test flag active: setting n_splits=2, epochs=2, trees=10 for rapid verification.\n")
        args.n_splits = 2
        args.epochs_trans = 2
        args.epochs_gnn = 2
        args.trees = 10

    print("=" * 90)
    print(f" EXPERIMENT 3: {args.n_splits}-FOLD CROSS-VALIDATION PIPELINE (10 SELECTED MODELS) ")
    print("=" * 90)

    results_dir = os.path.join(current_dir, "results_cv")
    tables_dir = os.path.join(results_dir, "tables")
    figures_dir = os.path.join(results_dir, "figures")
    preds_dir = os.path.join(results_dir, "predictions")

    os.makedirs(tables_dir, exist_ok=True)
    os.makedirs(figures_dir, exist_ok=True)
    os.makedirs(preds_dir, exist_ok=True)

    # 1. Load Data
    data_path = args.data_path if args.data_path else os.path.join(current_dir, "data", "Combined_data_weather.csv.xlsx")
    pipeline = GRYLDDataPipeline(data_path=data_path)
    pipeline.load_and_preprocess()

    n_samples = len(pipeline.df)
    y_full_original = pipeline.df[pipeline.target_col].values
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[Master CV Runner] Total Samples: {n_samples} | Folds: {args.n_splits} | Device: {device}\n")

    # Allocate Out-Of-Fold (OOF) Prediction Arrays
    oof_predictions = {m: np.zeros(n_samples, dtype=np.float64) for m in MODEL_NAMES}
    all_fold_metrics = []

    # -------------------------------------------------------------------------
    # Cross-Validation Loop across all n_splits
    # -------------------------------------------------------------------------
    for fold_idx, fold_data in pipeline.get_kfold_splits(n_splits=args.n_splits, shuffle=True, random_state=42):
        print("\n" + "#" * 90)
        print(f"  STARTING FOLD {fold_idx}/{args.n_splits} | Train: {len(fold_data['y_train'])} | Test: {len(fold_data['y_test'])}")
        print("#" * 90)

        train_df, test_df = fold_data['train_df'], fold_data['test_df']
        test_idx = fold_data['test_idx']
        X_train, X_test = fold_data['X_train'], fold_data['X_test']
        X_train_num, X_test_num = fold_data['X_train_num'], fold_data['X_test_num']
        y_train, y_test = fold_data['y_train'], fold_data['y_test']

        # -------------------------------------------------------------
        # 1. Stage-Aware Growth Transformer
        # -------------------------------------------------------------
        print(f"\n>>> [Fold {fold_idx}][1/10] Training Stage-Aware Growth Transformer...")
        stage_trans = StageAwareTransformer(d_model=64)
        stage_trans, p_trans, m_trans, _, _ = train_stage_transformer_with_history(
            stage_trans, X_train_num, y_train, X_test_num, y_test, 
            epochs=args.epochs_trans, lr=1e-3, device=device
        )
        oof_predictions['Transformer'][test_idx] = p_trans
        m_trans.update({'Fold': fold_idx, 'Category': MODEL_CATEGORIES['Transformer'], 'Model': 'Transformer'})
        all_fold_metrics.append(m_trans)
        print(f"  -> Fold {fold_idx} Transformer          | RMSE: {m_trans['RMSE']:.4f} | R2: {m_trans['R2']:.4f} | Pearson r: {m_trans['Pearson_r']:.4f}")

        # Extract Transformer Embeddings
        stage_trans.eval()
        with torch.no_grad():
            t_xnum_train = torch.tensor(X_train_num, dtype=torch.float32).to(device)
            t_xnum_test = torch.tensor(X_test_num, dtype=torch.float32).to(device)
            _, trans_emb_train = stage_trans(t_xnum_train)
            _, trans_emb_test = stage_trans(t_xnum_test)
            trans_emb_train = trans_emb_train.cpu().numpy()
            trans_emb_test = trans_emb_test.cpu().numpy()

        # -------------------------------------------------------------
        # 2. G3: Multi-Head Graph Attention Network (GAT)
        # -------------------------------------------------------------
        print(f"\n>>> [Fold {fold_idx}][2/10] Training G3: GAT (Multi-Head Attention)...")
        X_fold_full = np.vstack([X_train, X_test])
        y_fold_full = np.concatenate([y_train, y_test])
        n_train = len(y_train)

        train_mask = torch.zeros(len(y_fold_full), dtype=torch.bool)
        test_mask = torch.zeros(len(y_fold_full), dtype=torch.bool)
        train_mask[:n_train] = True
        test_mask[n_train:] = True

        knn_graph = build_knn_similarity_graph(X_fold_full, y=y_fold_full, k=5)
        gat = GATModel(in_channels=X_fold_full.shape[1], hidden_channels=64, heads=4)
        p_gat, m_gat, _, _ = train_gat_with_history(
            gat, knn_graph, train_mask, test_mask, epochs=args.epochs_gnn, lr=2e-3, device=device
        )
        oof_predictions['G3: GAT'][test_idx] = p_gat
        m_gat.update({'Fold': fold_idx, 'Category': MODEL_CATEGORIES['G3: GAT'], 'Model': 'G3: GAT'})
        all_fold_metrics.append(m_gat)
        print(f"  -> Fold {fold_idx} G3: GAT              | RMSE: {m_gat['RMSE']:.4f} | R2: {m_gat['R2']:.4f} | Pearson r: {m_gat['Pearson_r']:.4f}")

        # Extract GAT Embeddings
        with torch.no_grad():
            gat.eval()
            knn_x = knn_graph.x.to(device)
            knn_edge = knn_graph.edge_index.to(device)
            gat_emb_full = gat.get_embedding(knn_x, knn_edge).cpu().numpy()
            gat_emb_train, gat_emb_test = gat_emb_full[:n_train], gat_emb_full[n_train:]

        # -------------------------------------------------------------
        # 3. G4: Heterogeneous Graph Transformer (HGT)
        # -------------------------------------------------------------
        print(f"\n>>> [Fold {fold_idx}][3/10] Training G4: HGT (Bipartite GxE Graph)...")
        fold_full_df = pd.concat([train_df, test_df], ignore_index=True)
        hetero_graph = build_hetero_gxe_graph(fold_full_df, pipeline.numerical_cols)

        hgt = HGTModel(
            in_dim_g=hetero_graph['genotype'].x.shape[1],
            in_dim_e=hetero_graph['environment'].x.shape[1],
            edge_in_dim=hetero_graph['genotype', 'evaluated_in', 'environment'].edge_attr.shape[1],
            hidden_dim=64
        )
        p_hgt, m_hgt, _, _ = train_hgt_with_history(
            hgt, hetero_graph, train_mask, test_mask, epochs=args.epochs_gnn, lr=2e-3, device=device
        )
        oof_predictions['G4: HGT'][test_idx] = p_hgt
        m_hgt.update({'Fold': fold_idx, 'Category': MODEL_CATEGORIES['G4: HGT'], 'Model': 'G4: HGT'})
        all_fold_metrics.append(m_hgt)
        print(f"  -> Fold {fold_idx} G4: HGT              | RMSE: {m_hgt['RMSE']:.4f} | R2: {m_hgt['R2']:.4f} | Pearson r: {m_hgt['Pearson_r']:.4f}")

        # Extract HGT Embeddings
        with torch.no_grad():
            hgt.eval()
            hetero_device = hetero_graph.to(device)
            hgt_emb_full = hgt.get_edge_embedding(hetero_device).cpu().numpy()
            hgt_emb_train, hgt_emb_test = hgt_emb_full[:n_train], hgt_emb_full[n_train:]

        # -------------------------------------------------------------
        # 4. H9: Multi-Graph GNN
        # -------------------------------------------------------------
        print(f"\n>>> [Fold {fold_idx}][4/10] Evaluating H9: Multi-Graph GNN...")
        p_h9 = 0.5 * p_hgt + 0.5 * p_gat
        oof_predictions['H9: GNN'][test_idx] = p_h9
        m_h9 = evaluate_metrics(y_test, p_h9)
        m_h9.update({'Fold': fold_idx, 'Category': MODEL_CATEGORIES['H9: GNN'], 'Model': 'H9: GNN'})
        all_fold_metrics.append(m_h9)
        print(f"  -> Fold {fold_idx} H9: GNN              | RMSE: {m_h9['RMSE']:.4f} | R2: {m_h9['R2']:.4f} | Pearson r: {m_h9['Pearson_r']:.4f}")

        # -------------------------------------------------------------
        # 5. A4: CatBoost Regressor
        # -------------------------------------------------------------
        print(f"\n>>> [Fold {fold_idx}][5/10] Training A4: CatBoost Regressor...")
        _, p_cb, _, _ = train_catboost_with_loss(X_train, y_train, X_test, y_test, iterations=max(args.trees, 50))
        oof_predictions['A4: CatBoost'][test_idx] = p_cb
        m_cb = evaluate_metrics(y_test, p_cb)
        m_cb.update({'Fold': fold_idx, 'Category': MODEL_CATEGORIES['A4: CatBoost'], 'Model': 'A4: CatBoost'})
        all_fold_metrics.append(m_cb)
        print(f"  -> Fold {fold_idx} A4: CatBoost         | RMSE: {m_cb['RMSE']:.4f} | R2: {m_cb['R2']:.4f} | Pearson r: {m_cb['Pearson_r']:.4f}")

        # -------------------------------------------------------------
        # 6. A5: LightGBM Regressor
        # -------------------------------------------------------------
        print(f"\n>>> [Fold {fold_idx}][6/10] Training A5: LightGBM Regressor...")
        _, p_lgb, _, _ = train_lightgbm_with_loss(X_train, y_train, X_test, y_test, n_estimators=args.trees)
        oof_predictions['A5: LightGBM'][test_idx] = p_lgb
        m_lgb = evaluate_metrics(y_test, p_lgb)
        m_lgb.update({'Fold': fold_idx, 'Category': MODEL_CATEGORIES['A5: LightGBM'], 'Model': 'A5: LightGBM'})
        all_fold_metrics.append(m_lgb)
        print(f"  -> Fold {fold_idx} A5: LightGBM         | RMSE: {m_lgb['RMSE']:.4f} | R2: {m_lgb['R2']:.4f} | Pearson r: {m_lgb['Pearson_r']:.4f}")

        # -------------------------------------------------------------
        # 7. A3: XGBoost Regressor
        # -------------------------------------------------------------
        print(f"\n>>> [Fold {fold_idx}][7/10] Training A3: XGBoost Regressor...")
        _, p_xgb, _, _ = train_xgboost_with_loss(X_train, y_train, X_test, y_test, n_estimators=args.trees)
        oof_predictions['A3: XGBoost'][test_idx] = p_xgb
        m_xgb = evaluate_metrics(y_test, p_xgb)
        m_xgb.update({'Fold': fold_idx, 'Category': MODEL_CATEGORIES['A3: XGBoost'], 'Model': 'A3: XGBoost'})
        all_fold_metrics.append(m_xgb)
        print(f"  -> Fold {fold_idx} A3: XGBoost          | RMSE: {m_xgb['RMSE']:.4f} | R2: {m_xgb['R2']:.4f} | Pearson r: {m_xgb['Pearson_r']:.4f}")

        # -------------------------------------------------------------
        # 8. H7: GAT + Transformer + XGBoost
        # -------------------------------------------------------------
        print(f"\n>>> [Fold {fold_idx}][8/10] Training H7: GAT + Transformer + XGBoost...")
        gat_trans_train = np.hstack([gat_emb_train, trans_emb_train])
        gat_trans_test = np.hstack([gat_emb_test, trans_emb_test])
        _, p_h7, _, _ = train_hybrid_xgboost_head(
            gat_trans_train, X_train, y_train, gat_trans_test, X_test, y_test, n_estimators=args.trees
        )
        oof_predictions['H7: GAT + Transformer + XGBoost'][test_idx] = p_h7
        m_h7 = evaluate_metrics(y_test, p_h7)
        m_h7.update({'Fold': fold_idx, 'Category': MODEL_CATEGORIES['H7: GAT + Transformer + XGBoost'], 'Model': 'H7: GAT + Transformer + XGBoost'})
        all_fold_metrics.append(m_h7)
        print(f"  -> Fold {fold_idx} H7: GAT+Trans+XGB    | RMSE: {m_h7['RMSE']:.4f} | R2: {m_h7['R2']:.4f} | Pearson r: {m_h7['Pearson_r']:.4f}")

        # -------------------------------------------------------------
        # 9. H10: Multi-Graph GNN + Transformer + XGBoost
        # -------------------------------------------------------------
        print(f"\n>>> [Fold {fold_idx}][9/10] Training H10: GNN + Transformer + XGBoost...")
        multi_trans_train = np.hstack([hgt_emb_train, gat_emb_train, trans_emb_train])
        multi_trans_test = np.hstack([hgt_emb_test, gat_emb_test, trans_emb_test])
        _, p_h10, _, _ = train_hybrid_xgboost_head(
            multi_trans_train, X_train, y_train, multi_trans_test, X_test, y_test, n_estimators=args.trees
        )
        oof_predictions['H10: GNN + Transformer + XGBoost'][test_idx] = p_h10
        m_h10 = evaluate_metrics(y_test, p_h10)
        m_h10.update({'Fold': fold_idx, 'Category': MODEL_CATEGORIES['H10: GNN + Transformer + XGBoost'], 'Model': 'H10: GNN + Transformer + XGBoost'})
        all_fold_metrics.append(m_h10)
        print(f"  -> Fold {fold_idx} H10: Multi+Trans+XGB | RMSE: {m_h10['RMSE']:.4f} | R2: {m_h10['R2']:.4f} | Pearson r: {m_h10['Pearson_r']:.4f}")

        # -------------------------------------------------------------
        # 10. H8: HGT + Transformer + XGBoost (PRIMARY CANDIDATE)
        # -------------------------------------------------------------
        print(f"\n>>> [Fold {fold_idx}][10/10] Training H8: HGT + Transformer + XGBoost (PRIMARY CANDIDATE)...")
        hgt_trans_train = np.hstack([hgt_emb_train, trans_emb_train])
        hgt_trans_test = np.hstack([hgt_emb_test, trans_emb_test])
        _, p_h8, _, _ = train_hybrid_xgboost_head(
            hgt_trans_train, X_train, y_train, hgt_trans_test, X_test, y_test, n_estimators=args.trees
        )
        oof_predictions['H8: HGT + Transformer + XGBoost'][test_idx] = p_h8
        m_h8 = evaluate_metrics(y_test, p_h8)
        m_h8.update({'Fold': fold_idx, 'Category': MODEL_CATEGORIES['H8: HGT + Transformer + XGBoost'], 'Model': 'H8: HGT + Transformer + XGBoost'})
        all_fold_metrics.append(m_h8)
        print(f"  -> Fold {fold_idx} H8: HGT+Trans+XGB*   | RMSE: {m_h8['RMSE']:.4f} | R2: {m_h8['R2']:.4f} | Pearson r: {m_h8['Pearson_r']:.4f}  <-- PRIMARY CANDIDATE")

    # -------------------------------------------------------------------------
    # Cross-Validation Aggregations: Mean ± Std across Folds & Full OOF Metrics
    # -------------------------------------------------------------------------
    print("\n" + "=" * 90)
    print(" 5-FOLD CROSS-VALIDATION SUMMARY & OUT-OF-FOLD (OOF) EVALUATION ")
    print("=" * 90)

    all_fold_df = pd.DataFrame(all_fold_metrics)
    metric_cols = ['RMSE', 'MAE', 'R2', 'Pearson_r', 'MAPE']

    # Compute Grouped Mean and Std
    summary_rows = []
    for model_name in MODEL_NAMES:
        sub = all_fold_df[all_fold_df['Model'] == model_name]
        row = {
            'Category': MODEL_CATEGORIES[model_name],
            'Model': model_name,
            'RMSE_Mean': sub['RMSE'].mean(),
            'RMSE_Std': sub['RMSE'].std(),
            'MAE_Mean': sub['MAE'].mean(),
            'MAE_Std': sub['MAE'].std(),
            'R2_Mean': sub['R2'].mean(),
            'R2_Std': sub['R2'].std(),
            'Pearson_r_Mean': sub['Pearson_r'].mean(),
            'Pearson_r_Std': sub['Pearson_r'].std(),
            'MAPE_Mean': sub['MAPE'].mean(),
            'MAPE_Std': sub['MAPE'].std(),
            # Human readable report strings
            'RMSE_Report': f"{sub['RMSE'].mean():.4f} ± {sub['RMSE'].std():.4f}",
            'R2_Report': f"{sub['R2'].mean():.4f} ± {sub['R2'].std():.4f}",
            'Pearson_r_Report': f"{sub['Pearson_r'].mean():.4f} ± {sub['Pearson_r'].std():.4f}"
        }
        summary_rows.append(row)

    cv_summary_df = pd.DataFrame(summary_rows)

    # Compute Full OOF metrics directly on concatenated predictions (all 67,600 samples)
    oof_rows = []
    for model_name in MODEL_NAMES:
        m_oof = evaluate_metrics(y_full_original, oof_predictions[model_name])
        m_oof.update({'Category': MODEL_CATEGORIES[model_name], 'Model': model_name})
        oof_rows.append(m_oof)
    oof_summary_df = pd.DataFrame(oof_rows)[['Category', 'Model', 'RMSE', 'MAE', 'R2', 'Pearson_r', 'MAPE']]

    # Print summary table
    print("\n5-FOLD CROSS-VALIDATION RESULTS (Mean ± Std):")
    print(cv_summary_df[['Category', 'Model', 'R2_Report', 'RMSE_Report', 'Pearson_r_Report']].to_string(index=False))

    # -------------------------------------------------------------------------
    # Save Artifacts to Excel, CSV, Markdown, and 300 DPI Figures
    # -------------------------------------------------------------------------
    print("\n" + "=" * 90)
    print(" SAVING CV EXCEL WORKBOOKS AND 300 DPI PUBLICATION FIGURES ")
    print("=" * 90)

    # 1. Save Full Out-Of-Fold Predictions Excel (all 67,600 rows)
    oof_excel_path = os.path.join(preds_dir, "cv_oof_predictions.xlsx")
    save_cv_oof_predictions(oof_predictions, y_full_original, oof_excel_path, metadata_df=pipeline.df)

    # 2. Save CV Metrics Summary Excel (3 Sheets), CSV & Markdown
    save_cv_metrics_summary(all_fold_df, cv_summary_df, oof_summary_df, tables_dir, name="cv_models_comparison")

    # 3. Generate 300 DPI Visualizations
    plot_cv_model_comparison_bars(cv_summary_df, figures_dir)
    plot_actual_vs_predicted_grid(oof_predictions, y_full_original, figures_dir)

    print("\n" + "=" * 90)
    print(" 5-FOLD CROSS-VALIDATION PIPELINE COMPLETED SUCCESSFULLY! ")
    print(f" Summary Excel:     {os.path.join(tables_dir, 'cv_models_comparison.xlsx')}")
    print(f" Detailed CSV:      {os.path.join(tables_dir, 'cv_models_comparison_summary.csv')}")
    print(f" OOF Predictions:   {oof_excel_path}")
    print(f" Figures Directory: {figures_dir}")
    print("=" * 90)

if __name__ == "__main__":
    main()
