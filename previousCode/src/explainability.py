import numpy as np
import torch
import shap

def compute_tree_shap_importance(model, X_sample, feature_names, max_display=15):
    """
    Computes Tree SHAP values for tree-based models (XGBoost, Random Forest).
    """
    try:
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_sample)
        
        # Mean absolute SHAP value per feature
        mean_shap = np.mean(np.abs(shap_values), axis=0)
        top_indices = np.argsort(mean_shap)[::-1][:max_display]
        
        top_features = [feature_names[i] for i in top_indices]
        top_scores = mean_shap[top_indices]
        
        return top_features, top_scores, shap_values
    except Exception as e:
        print(f"[Explainability] SHAP calculation note: {e}")
        # Fallback to feature_importances_
        importances = getattr(model, 'feature_importances_', None)
        if importances is not None:
            top_indices = np.argsort(importances)[::-1][:max_display]
            top_features = [feature_names[i] for i in top_indices]
            top_scores = importances[top_indices]
            return top_features, top_scores, None
        return [], [], None

def extract_stage_transformer_attention(transformer_model, X_num_tensor):
    """
    Extracts attention weights across the 5 growth stages:
    [GC, H, A, GF, M]
    """
    transformer_model.eval()
    with torch.no_grad():
        _, attn_weights = transformer_model(X_num_tensor, return_attn=True)
        # attn_weights shape: (batch, 5, 1) -> average across batch
        mean_attn = attn_weights.squeeze(-1).mean(dim=0).cpu().numpy()
    return mean_attn
