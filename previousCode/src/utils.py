import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

def save_tables(df, base_path, table_name):
    """
    Saves DataFrame in CSV and Markdown formats.
    """
    os.makedirs(base_path, exist_ok=True)
    csv_path = os.path.join(base_path, f"{table_name}.csv")
    md_path = os.path.join(base_path, f"{table_name}.md")
    
    df.to_csv(csv_path, index=False)
    try:
        md_content = df.to_markdown(index=False)
    except Exception:
        md_content = df.to_string(index=False)
        
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(md_content)
        
    print(f"[Utils] Table saved: {csv_path} and {md_path}")

def plot_model_comparison_bars(results_df, output_dir):
    """
    Plots high-res barplots of R² and RMSE across all models.
    """
    os.makedirs(output_dir, exist_ok=True)
    sns.set_theme(style="whitegrid", font_scale=1.1)
    
    # 1. R² Comparison
    plt.figure(figsize=(12, 6))
    df_sorted = results_df.sort_values(by='R2', ascending=False)
    ax = sns.barplot(data=df_sorted, x='Model', y='R2', hue='Category', dodge=False, palette='crest')
    plt.title('Comprehensive Model Performance Comparison (R² Score) — Higher is Better', fontsize=14, fontweight='bold', pad=12)
    plt.ylabel('Coefficient of Determination (R²)', fontsize=12, fontweight='bold')
    plt.xlabel('Architecture', fontsize=12, fontweight='bold')
    plt.xticks(rotation=35, ha='right')
    plt.ylim(0, 1.0)
    plt.legend(title='Category', loc='lower right')
    plt.tight_layout()
    r2_path = os.path.join(output_dir, "model_r2_comparison.png")
    plt.savefig(r2_path, dpi=300)
    plt.close()
    
    # 2. RMSE Comparison
    plt.figure(figsize=(12, 6))
    df_sorted_rmse = results_df.sort_values(by='RMSE', ascending=True)
    ax = sns.barplot(data=df_sorted_rmse, x='Model', y='RMSE', hue='Category', dodge=False, palette='flare')
    plt.title('Comprehensive Model Error Comparison (RMSE) — Lower is Better', fontsize=14, fontweight='bold', pad=12)
    plt.ylabel('Root Mean Squared Error (RMSE)', fontsize=12, fontweight='bold')
    plt.xlabel('Architecture', fontsize=12, fontweight='bold')
    plt.xticks(rotation=35, ha='right')
    plt.legend(title='Category', loc='upper left')
    plt.tight_layout()
    rmse_path = os.path.join(output_dir, "model_rmse_comparison.png")
    plt.savefig(rmse_path, dpi=300)
    plt.close()

def plot_actual_vs_predicted(models_dict, y_test, output_dir, max_points=2000):
    """
    Plots 2x2 grid of Actual vs Predicted Grain Yield for the 4 top models.
    """
    os.makedirs(output_dir, exist_ok=True)
    sns.set_theme(style="white", font_scale=1.0)
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    axes = axes.flatten()
    
    # Subsample points for clarity if dataset is large
    if len(y_test) > max_points:
        idx = np.random.RandomState(42).choice(len(y_test), size=max_points, replace=False)
        y_test_sub = y_test[idx]
    else:
        idx = np.arange(len(y_test))
        y_test_sub = y_test
        
    for i, (model_name, y_pred) in enumerate(list(models_dict.items())[:4]):
        ax = axes[i]
        y_pred_sub = y_pred[idx]
        
        ax.scatter(y_test_sub, y_pred_sub, alpha=0.35, edgecolors='none', color='#1f77b4', s=25)
        
        # 1:1 diagonal line
        min_val = min(y_test_sub.min(), y_pred_sub.min())
        max_val = max(y_test_sub.max(), y_pred_sub.max())
        ax.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='1:1 Line')
        
        # Linear regression trend
        m, b = np.polyfit(y_test_sub, y_pred_sub, 1)
        ax.plot(y_test_sub, m*y_test_sub + b, color='darkblue', lw=1.5, label=f'Fit: y={m:.2f}x+{b:.2f}')
        
        r2 = 1 - np.sum((y_test - y_pred)**2) / np.sum((y_test - np.mean(y_test))**2)
        rmse = np.sqrt(np.mean((y_test - y_pred)**2))
        
        ax.set_title(f"{model_name}\n$R^2$ = {r2:.4f} | RMSE = {rmse:.4f}", fontsize=12, fontweight='bold')
        ax.set_xlabel('Actual Grain Yield (GRYLD)', fontsize=11)
        ax.set_ylabel('Predicted Grain Yield (GRYLD)', fontsize=11)
        ax.legend(loc='upper left', frameon=True)
        ax.grid(True, linestyle=':', alpha=0.6)
        
    plt.tight_layout()
    plot_path = os.path.join(output_dir, "actual_vs_predicted_best_models.png")
    plt.savefig(plot_path, dpi=300)
    plt.close()

def plot_ablation_bars(ablation_df, output_dir):
    """
    Plots Ablation Study bar chart.
    """
    os.makedirs(output_dir, exist_ok=True)
    plt.figure(figsize=(10, 5))
    sns.set_theme(style="whitegrid", font_scale=1.1)
    
    ax = sns.barplot(data=ablation_df, x='Configuration', y='R2', palette='viridis')
    plt.title('Ablation Study: Contribution of Architecture Components (R²)', fontsize=13, fontweight='bold', pad=12)
    plt.ylabel('R² Score', fontsize=12, fontweight='bold')
    plt.xlabel('Component Configuration', fontsize=12, fontweight='bold')
    plt.xticks(rotation=20, ha='right')
    plt.ylim(0, 1.0)
    
    for p in ax.patches:
        ax.annotate(f"{p.get_height():.4f}", 
                    (p.get_x() + p.get_width() / 2., p.get_height() / 2.),
                    ha='center', va='center', fontsize=10, color='white', fontweight='bold', rotation=90)
                    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "ablation_study_comparison.png"), dpi=300)
    plt.close()

def plot_stage_attention(attn_weights, output_dir):
    """
    Plots attention weights across the 5 growth stages.
    """
    os.makedirs(output_dir, exist_ok=True)
    stages = ['GC (Germination)', 'H (Heading)', 'A (Anthesis)', 'GF (Grain Filling)', 'M (Maturity)']
    
    plt.figure(figsize=(8, 4))
    sns.set_theme(style="whitegrid", font_scale=1.1)
    
    ax = sns.barplot(x=stages, y=attn_weights, palette='mako')
    plt.title('Stage-Aware Growth Transformer: Learned Attention Weights Across Phenological Stages', fontsize=12, fontweight='bold', pad=12)
    plt.ylabel('Mean Self-Attention Weight', fontsize=11, fontweight='bold')
    plt.xlabel('Crop Developmental Stage', fontsize=11, fontweight='bold')
    plt.xticks(rotation=15, ha='right')
    
    for p in ax.patches:
        ax.annotate(f"{p.get_height():.3f}", 
                    (p.get_x() + p.get_width() / 2., p.get_height()),
                    ha='center', va='bottom', fontsize=10, fontweight='bold', xytext=(0, 3), textcoords='offset points')
                    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "stage_transformer_attention_weights.png"), dpi=300)
    plt.close()
