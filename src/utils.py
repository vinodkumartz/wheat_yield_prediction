import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

def save_excel_predictions(predictions_dict, y_true, filepath):
    """
    Saves all predictions and residuals to Excel:
      Sheet 1: 'Predictions' (Ground Truth, Model Predictions, Residuals)
      Sheet 2: 'Residual_Statistics' (Mean, Std, Min, Max, MAE of residuals)
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    
    # 1. Main DataFrame
    df_preds = pd.DataFrame({'Sample_Index': np.arange(len(y_true)), 'Actual_GRYLD': y_true})
    
    residual_stats = []
    
    for model_name, p_vals in predictions_dict.items():
        clean_col = "Pred_" + model_name.replace(":", "").replace(" ", "_").replace("*", "").replace("+", "_").replace("(", "").replace(")", "")
        res_col = "Residual_" + model_name.replace(":", "").replace(" ", "_").replace("*", "").replace("+", "_").replace("(", "").replace(")", "")
        
        df_preds[clean_col] = p_vals
        residual = y_true - p_vals
        df_preds[res_col] = residual
        
        residual_stats.append({
            'Model': model_name,
            'Mean_Residual': float(np.mean(residual)),
            'Std_Residual': float(np.std(residual)),
            'Max_Error': float(np.max(np.abs(residual))),
            'MAE': float(np.mean(np.abs(residual))),
            'RMSE': float(np.sqrt(np.mean(residual**2)))
        })
        
    df_stats = pd.DataFrame(residual_stats)
    
    with pd.ExcelWriter(filepath, engine='openpyxl') as writer:
        df_preds.to_excel(writer, sheet_name='Predictions', index=False)
        df_stats.to_excel(writer, sheet_name='Residual_Statistics', index=False)
        
    print(f"[Utils] Predictions saved to Excel: {filepath}")

def save_excel_loss_history(loss_dict, filepath):
    """
    Saves loss history to Excel:
      Sheet 'All_Losses': Long-format table with Model, Step, Train_Loss, Val_Loss
      Plus individual sheets for each model.
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    
    combined_rows = []
    model_dfs = {}
    
    for model_name, loss_info in loss_dict.items():
        train_l = loss_info.get('train_loss', [])
        val_l = loss_info.get('val_loss', [])
        max_len = max(len(train_l), len(val_l))
        
        rows = []
        for i in range(max_len):
            tl = train_l[i] if i < len(train_l) else np.nan
            vl = val_l[i] if i < len(val_l) else np.nan
            step = i + 1
            rows.append({'Epoch_or_Iteration': step, 'Train_Loss': tl, 'Val_Loss': vl})
            combined_rows.append({'Model': model_name, 'Epoch_or_Iteration': step, 'Train_Loss': tl, 'Val_Loss': vl})
            
        clean_sheet = model_name.replace(":", "").replace(" ", "_").replace("*", "").replace("+", "_").replace("(", "").replace(")", "")[:31]
        model_dfs[clean_sheet] = pd.DataFrame(rows)
        
    df_combined = pd.DataFrame(combined_rows)
    
    with pd.ExcelWriter(filepath, engine='openpyxl') as writer:
        df_combined.to_excel(writer, sheet_name='All_Losses_Summary', index=False)
        for sheet_name, m_df in model_dfs.items():
            m_df.to_excel(writer, sheet_name=sheet_name, index=False)
            
    print(f"[Utils] Loss history saved to Excel: {filepath}")

def save_excel_metrics(metrics_df, base_path, name="all_models_comparison"):
    """
    Saves comparison metrics in Excel, CSV, and Markdown formats.
    """
    os.makedirs(base_path, exist_ok=True)
    excel_path = os.path.join(base_path, f"{name}.xlsx")
    csv_path = os.path.join(base_path, f"{name}.csv")
    md_path = os.path.join(base_path, f"{name}.md")
    
    metrics_df.to_excel(excel_path, index=False, engine='openpyxl')
    metrics_df.to_csv(csv_path, index=False)
    
    try:
        md_text = metrics_df.to_markdown(index=False)
    except Exception:
        md_text = metrics_df.to_string(index=False)
        
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(md_text)
        
    print(f"[Utils] Metrics saved to: {excel_path}, {csv_path}, {md_path}")

def plot_training_loss_curves(loss_dict, output_dir):
    """
    Plots multi-panel 300 DPI loss convergence curves for trainable models.
    """
    os.makedirs(output_dir, exist_ok=True)
    sns.set_theme(style="whitegrid", font_scale=1.0)
    
    models_to_plot = [m for m, d in loss_dict.items() if len(d.get('train_loss', [])) > 0 or len(d.get('val_loss', [])) > 0]
    n_models = len(models_to_plot)
    if n_models == 0:
        return
        
    cols = 3
    rows = int(np.ceil(n_models / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(15, 4 * rows))
    axes = np.array(axes).flatten()
    
    for i, model_name in enumerate(models_to_plot):
        ax = axes[i]
        d = loss_dict[model_name]
        tr = d.get('train_loss', [])
        vl = d.get('val_loss', [])
        
        if len(tr) > 0:
            ax.plot(np.arange(1, len(tr) + 1), tr, label='Train Loss', color='#1f77b4', lw=2)
        if len(vl) > 0:
            ax.plot(np.arange(1, len(vl) + 1), vl, label='Val/Test Loss', color='#d62728', lw=2, linestyle='--')
            
        ax.set_title(f"{model_name}", fontsize=11, fontweight='bold')
        ax.set_xlabel('Epoch / Iteration', fontsize=10)
        ax.set_ylabel('Loss (RMSE)', fontsize=10)
        ax.legend(loc='upper right', frameon=True)
        ax.grid(True, linestyle=':', alpha=0.6)
        
    # Hide unused subplots
    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)
        
    plt.tight_layout()
    plot_path = os.path.join(output_dir, "training_loss_curves.png")
    plt.savefig(plot_path, dpi=300)
    plt.close()
    print(f"[Utils] Loss curves figure saved: {plot_path}")

def plot_model_comparison_bars(results_df, output_dir):
    """
    Plots publication barplots of R² and RMSE across the selected models.
    """
    os.makedirs(output_dir, exist_ok=True)
    sns.set_theme(style="whitegrid", font_scale=1.1)
    
    # R² Barplot
    plt.figure(figsize=(11, 6))
    df_r2 = results_df.sort_values(by='R2', ascending=False)
    ax = sns.barplot(data=df_r2, x='Model', y='R2', hue='Category', dodge=False, palette='crest')
    plt.title('Selected Models Evaluation (R² Score) — Higher is Better', fontsize=13, fontweight='bold', pad=12)
    plt.ylabel('Coefficient of Determination (R²)', fontsize=11, fontweight='bold')
    plt.xlabel('Model Architecture', fontsize=11, fontweight='bold')
    plt.xticks(rotation=30, ha='right')
    plt.ylim(0, 1.0)
    plt.legend(title='Category', loc='lower right')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "model_r2_comparison.png"), dpi=300)
    plt.close()
    
    # RMSE Barplot
    plt.figure(figsize=(11, 6))
    df_rmse = results_df.sort_values(by='RMSE', ascending=True)
    ax = sns.barplot(data=df_rmse, x='Model', y='RMSE', hue='Category', dodge=False, palette='flare')
    plt.title('Selected Models Prediction Error (RMSE) — Lower is Better', fontsize=13, fontweight='bold', pad=12)
    plt.ylabel('Root Mean Squared Error (RMSE)', fontsize=11, fontweight='bold')
    plt.xlabel('Model Architecture', fontsize=11, fontweight='bold')
    plt.xticks(rotation=30, ha='right')
    plt.legend(title='Category', loc='upper left')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "model_rmse_comparison.png"), dpi=300)
    plt.close()

def plot_actual_vs_predicted_grid(predictions_dict, y_true, output_dir, max_points=2000):
    """
    Plots a multi-panel grid of Actual vs Predicted Grain Yield with 1:1 regression fit.
    """
    os.makedirs(output_dir, exist_ok=True)
    sns.set_theme(style="white", font_scale=1.0)
    
    top_models = list(predictions_dict.keys())[:4]
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    axes = axes.flatten()
    
    if len(y_true) > max_points:
        idx = np.random.RandomState(42).choice(len(y_true), size=max_points, replace=False)
        y_sub = y_true[idx]
    else:
        idx = np.arange(len(y_true))
        y_sub = y_true
        
    for i, model_name in enumerate(top_models):
        ax = axes[i]
        p_sub = predictions_dict[model_name][idx]
        
        ax.scatter(y_sub, p_sub, alpha=0.35, edgecolors='none', color='#1f77b4', s=25)
        
        min_v = min(y_sub.min(), p_sub.min())
        max_v = max(y_sub.max(), p_sub.max())
        ax.plot([min_v, max_v], [min_v, max_v], 'r--', lw=2, label='1:1 Line')
        
        m, b = np.polyfit(y_sub, p_sub, 1)
        ax.plot(y_sub, m*y_sub + b, color='darkblue', lw=1.5, label=f'Fit: y={m:.2f}x+{b:.2f}')
        
        r2 = 1 - np.sum((y_true - predictions_dict[model_name])**2) / np.sum((y_true - np.mean(y_true))**2)
        rmse = np.sqrt(np.mean((y_true - predictions_dict[model_name])**2))
        
        ax.set_title(f"{model_name}\n$R^2$ = {r2:.4f} | RMSE = {rmse:.4f}", fontsize=12, fontweight='bold')
        ax.set_xlabel('Actual Grain Yield (GRYLD)', fontsize=11)
        ax.set_ylabel('Predicted Grain Yield (GRYLD)', fontsize=11)
        ax.legend(loc='upper left', frameon=True)
        ax.grid(True, linestyle=':', alpha=0.6)
        
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "actual_vs_predicted_grid.png"), dpi=300)
    plt.close()

def plot_stage_attention(attn_weights, output_dir):
    """
    Plots attention weights across the 5 phenological growth stages.
    """
    os.makedirs(output_dir, exist_ok=True)
    stages = ['GC (Germination)', 'H (Heading)', 'A (Anthesis)', 'GF (Grain Filling)', 'M (Maturity)']
    
    plt.figure(figsize=(8, 4))
    sns.set_theme(style="whitegrid", font_scale=1.1)
    
    ax = sns.barplot(x=stages, y=attn_weights, palette='mako')
    plt.title('Stage-Aware Transformer: Attention Weights Across Phenological Stages', fontsize=12, fontweight='bold', pad=12)
    plt.ylabel('Mean Attention Weight', fontsize=11, fontweight='bold')
    plt.xlabel('Crop Growth Stage', fontsize=11, fontweight='bold')
    plt.xticks(rotation=15, ha='right')
    
    for p in ax.patches:
        ax.annotate(f"{p.get_height():.3f}", 
                    (p.get_x() + p.get_width() / 2., p.get_height()),
                    ha='center', va='bottom', fontsize=10, fontweight='bold', xytext=(0, 3), textcoords='offset points')
                    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "stage_transformer_attention.png"), dpi=300)
    plt.close()

def save_cv_metrics_summary(all_fold_df, cv_summary_df, oof_summary_df, base_path, name="cv_models_comparison"):
    """
    Saves complete 5-Fold cross-validation metrics across multiple sheets in Excel, CSV, and Markdown.
      Sheet 1: 'CV_Summary_Mean_Std' - Grouped Mean ± Std across folds
      Sheet 2: 'All_Folds_Detailed' - Metrics for each individual fold
      Sheet 3: 'OOF_Overall_Metrics' - Metrics computed on entire concatenated Out-of-Fold predictions
    """
    os.makedirs(base_path, exist_ok=True)
    excel_path = os.path.join(base_path, f"{name}.xlsx")
    csv_path = os.path.join(base_path, f"{name}_summary.csv")
    md_path = os.path.join(base_path, f"{name}_summary.md")
    
    with pd.ExcelWriter(excel_path, engine='openpyxl') as writer:
        cv_summary_df.to_excel(writer, sheet_name='CV_Summary_Mean_Std', index=False)
        all_fold_df.to_excel(writer, sheet_name='All_Folds_Detailed', index=False)
        if oof_summary_df is not None:
            oof_summary_df.to_excel(writer, sheet_name='OOF_Overall_Metrics', index=False)
            
    cv_summary_df.to_csv(csv_path, index=False)
    
    try:
        md_text = cv_summary_df.to_markdown(index=False)
    except Exception:
        md_text = cv_summary_df.to_string(index=False)
        
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(md_text)
        
    print(f"[Utils] CV Metrics saved to: {excel_path}, {csv_path}, {md_path}")

def save_cv_oof_predictions(oof_predictions_dict, y_true, filepath, metadata_df=None):
    """
    Saves full Out-Of-Fold predictions and residuals across all 67,600 samples into Excel.
      Sheet 1: 'OOF_Predictions' (Ground truth, per-model OOF predictions, residuals)
      Sheet 2: 'OOF_Residual_Stats' (Mean, Std, MAE, RMSE of residuals)
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    
    df_preds = pd.DataFrame({'Sample_Index': np.arange(len(y_true)), 'Actual_GRYLD': y_true})
    if metadata_df is not None:
        for col in ['Environment', 'Genotypes', 'Stages']:
            if col in metadata_df.columns:
                df_preds[col] = metadata_df[col].values
                
    residual_stats = []
    for model_name, p_vals in oof_predictions_dict.items():
        clean_col = "OOF_Pred_" + model_name.replace(":", "").replace(" ", "_").replace("*", "").replace("+", "_").replace("(", "").replace(")", "")
        res_col = "OOF_Res_" + model_name.replace(":", "").replace(" ", "_").replace("*", "").replace("+", "_").replace("(", "").replace(")", "")
        
        df_preds[clean_col] = p_vals
        residual = y_true - p_vals
        df_preds[res_col] = residual
        
        residual_stats.append({
            'Model': model_name,
            'Mean_Residual': float(np.mean(residual)),
            'Std_Residual': float(np.std(residual)),
            'Max_Error': float(np.max(np.abs(residual))),
            'MAE': float(np.mean(np.abs(residual))),
            'RMSE': float(np.sqrt(np.mean(residual**2)))
        })
        
    df_stats = pd.DataFrame(residual_stats)
    with pd.ExcelWriter(filepath, engine='openpyxl') as writer:
        df_preds.to_excel(writer, sheet_name='OOF_Predictions', index=False)
        df_stats.to_excel(writer, sheet_name='OOF_Residual_Statistics', index=False)
        
    print(f"[Utils] Full OOF predictions saved to Excel: {filepath}")

def plot_cv_model_comparison_bars(cv_summary_df, output_dir):
    """
    Generates 300 DPI bar charts with error bars (mean ± std across folds) for R² and RMSE.
    """
    os.makedirs(output_dir, exist_ok=True)
    sns.set_theme(style="whitegrid", font_scale=1.1)
    
    if 'Model' not in cv_summary_df.columns or 'R2_Mean' not in cv_summary_df.columns:
        return
        
    # Plot R²
    plt.figure(figsize=(12, 6))
    order = cv_summary_df.sort_values(by='R2_Mean', ascending=False)['Model']
    plt.barh(
        y=cv_summary_df['Model'], 
        width=cv_summary_df['R2_Mean'],
        xerr=cv_summary_df['R2_Std'] if 'R2_Std' in cv_summary_df.columns else None,
        color='cornflowerblue',
        capsize=4,
        edgecolor='black',
        alpha=0.85
    )
    plt.title('5-Fold Cross-Validation: Model Comparison (R² Score ± Std)', fontsize=14, fontweight='bold', pad=15)
    plt.xlabel('R² Score (Mean across 5 Folds)', fontsize=12, fontweight='bold')
    plt.ylabel('Model', fontsize=12, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "cv_model_r2_comparison.png"), dpi=300)
    plt.close()
    
    # Plot RMSE
    plt.figure(figsize=(12, 6))
    plt.barh(
        y=cv_summary_df['Model'], 
        width=cv_summary_df['RMSE_Mean'],
        xerr=cv_summary_df['RMSE_Std'] if 'RMSE_Std' in cv_summary_df.columns else None,
        color='coral',
        capsize=4,
        edgecolor='black',
        alpha=0.85
    )
    plt.title('5-Fold Cross-Validation: Model Comparison (RMSE ± Std - Lower is Better)', fontsize=14, fontweight='bold', pad=15)
    plt.xlabel('RMSE (Mean across 5 Folds)', fontsize=12, fontweight='bold')
    plt.ylabel('Model', fontsize=12, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "cv_model_rmse_comparison.png"), dpi=300)
    plt.close()

