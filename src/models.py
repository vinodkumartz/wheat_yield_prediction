import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch_geometric.nn import GATConv, HeteroConv, SAGEConv
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostRegressor

# -------------------------------------------------------------
# 1. Stage-Aware Growth Transformer
# -------------------------------------------------------------
class StageAwareTransformer(nn.Module):
    """
    Selected Model 1: Stage-Aware Growth Transformer
    Models temporal canopy transitions across 5 sequential growth stages:
    GC (Germination) -> H (Heading) -> A (Anthesis) -> GF (Grain Filling) -> M (Maturity)
    """
    def __init__(self, d_model=64, nhead=4, num_layers=2, dim_feedforward=128, dropout=0.1):
        super(StageAwareTransformer, self).__init__()
        self.d_model = d_model
        
        # Token projection: (NDVI, CT) -> d_model
        self.stage_proj = nn.Linear(2, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, 5, d_model) * 0.02)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            activation='gelu'
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # Attentive pooling
        self.attn_pool = nn.Sequential(
            nn.Linear(d_model, 1),
            nn.Softmax(dim=1)
        )
        
        # Standalone regression head
        self.head = nn.Sequential(
            nn.Linear(d_model, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1)
        )
        
    def forward(self, x_num, return_attn=False):
        # Extract NDVI (indices 12:17) and CT (indices 17:21)
        ndvi = x_num[:, 12:17]
        ct = x_num[:, 17:21]
        
        s1 = torch.stack([ndvi[:, 0], torch.zeros_like(ndvi[:, 0])], dim=-1)
        s2 = torch.stack([ndvi[:, 1], ct[:, 0]], dim=-1)
        s3 = torch.stack([ndvi[:, 2], ct[:, 1]], dim=-1)
        s4 = torch.stack([ndvi[:, 3], ct[:, 2]], dim=-1)
        s5 = torch.stack([ndvi[:, 4], ct[:, 3]], dim=-1)
        
        stages = torch.stack([s1, s2, s3, s4, s5], dim=1)
        tokens = self.stage_proj(stages) + self.pos_emb
        h = self.transformer_encoder(tokens)
        
        attn_weights = self.attn_pool(h)
        pooled = torch.sum(h * attn_weights, dim=1)
        out = self.head(pooled).squeeze(-1)
        
        if return_attn:
            return out, pooled, attn_weights
        return out, pooled

# -------------------------------------------------------------
# 2. G3: Multi-Head Graph Attention Network (GAT)
# -------------------------------------------------------------
class GATModel(nn.Module):
    """
    Selected Model 2 (G3): GAT with Multi-Head Attention
    """
    def __init__(self, in_channels, hidden_channels=64, heads=4, out_channels=1, dropout=0.1):
        super(GATModel, self).__init__()
        self.lin_in = nn.Linear(in_channels, hidden_channels * heads)
        self.conv1 = GATConv(hidden_channels * heads, hidden_channels, heads=heads, dropout=dropout)
        self.bn1 = nn.BatchNorm1d(hidden_channels * heads)
        self.conv2 = GATConv(hidden_channels * heads, hidden_channels, heads=1, dropout=dropout)
        self.bn2 = nn.BatchNorm1d(hidden_channels)
        self.dropout = nn.Dropout(dropout)
        
        self.fc = nn.Sequential(
            nn.Linear(hidden_channels, 64),
            nn.ReLU(),
            nn.Linear(64, out_channels)
        )
        
    def forward(self, x, edge_index):
        h = F.relu(self.lin_in(x))
        x1 = self.conv1(h, edge_index)
        x1 = F.elu(self.bn1(x1)) + h
        x1 = self.dropout(x1)
        
        x2 = self.conv2(x1, edge_index)
        x2 = F.elu(self.bn2(x2))
        x2 = self.dropout(x2)
        
        out = self.fc(x2).squeeze(-1)
        return out
        
    def get_embedding(self, x, edge_index):
        h = F.relu(self.lin_in(x))
        x1 = self.conv1(h, edge_index)
        x1 = F.elu(self.bn1(x1)) + h
        x2 = self.conv2(x1, edge_index)
        x2 = F.elu(self.bn2(x2))
        return x2

# -------------------------------------------------------------
# 3. G4: Heterogeneous Graph Transformer (HGT)
# -------------------------------------------------------------
class HGTModel(nn.Module):
    """
    Selected Model 4 (G4): Heterogeneous Graph Transformer (Bipartite GxE)
    """
    def __init__(self, in_dim_g, in_dim_e, edge_in_dim, hidden_dim=64):
        super(HGTModel, self).__init__()
        self.g_lin = nn.Linear(in_dim_g, hidden_dim)
        self.e_lin = nn.Linear(in_dim_e, hidden_dim)
        
        self.conv1 = HeteroConv({
            ('genotype', 'evaluated_in', 'environment'): SAGEConv((hidden_dim, hidden_dim), hidden_dim),
            ('environment', 'hosts', 'genotype'): SAGEConv((hidden_dim, hidden_dim), hidden_dim)
        }, aggr='sum')
        
        self.edge_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2 + edge_in_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )
        
    def forward(self, hetero_data):
        x_dict = {
            'genotype': F.relu(self.g_lin(hetero_data['genotype'].x)),
            'environment': F.relu(self.e_lin(hetero_data['environment'].x))
        }
        edge_index = hetero_data['genotype', 'evaluated_in', 'environment'].edge_index
        edge_attr = hetero_data['genotype', 'evaluated_in', 'environment'].edge_attr
        
        x_dict_out = self.conv1(x_dict, hetero_data.edge_index_dict)
        g_emb = x_dict_out['genotype'][edge_index[0]]
        e_emb = x_dict_out['environment'][edge_index[1]]
        
        edge_feat = torch.cat([g_emb, e_emb, edge_attr], dim=-1)
        out = self.edge_mlp(edge_feat).squeeze(-1)
        return out
        
    def get_edge_embedding(self, hetero_data):
        x_dict = {
            'genotype': F.relu(self.g_lin(hetero_data['genotype'].x)),
            'environment': F.relu(self.e_lin(hetero_data['environment'].x))
        }
        edge_index = hetero_data['genotype', 'evaluated_in', 'environment'].edge_index
        x_dict_out = self.conv1(x_dict, hetero_data.edge_index_dict)
        g_emb = x_dict_out['genotype'][edge_index[0]]
        e_emb = x_dict_out['environment'][edge_index[1]]
        return torch.cat([g_emb, e_emb], dim=-1)

# -------------------------------------------------------------
# 4. H9: Multi-Graph GNN
# -------------------------------------------------------------
class MultiGraph_GNN(nn.Module):
    """
    Selected Model 3 (H9): Multi-Graph GNN
    Fuses Bipartite GxE Hetero Representation and Similarity GAT Representation.
    """
    def __init__(self, in_dim_g, in_dim_e, edge_in_dim, in_channels_num, hidden_dim=64, dropout=0.1):
        super(MultiGraph_GNN, self).__init__()
        self.hgt = HGTModel(in_dim_g, in_dim_e, edge_in_dim, hidden_dim=hidden_dim)
        self.gat = GATModel(in_channels=in_channels_num, hidden_channels=64, heads=4, dropout=dropout)
        
        self.head = nn.Sequential(
            nn.Linear(hidden_dim * 2 + 64, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )
        
    def forward(self, hetero_data, x_num, edge_index_knn):
        hgt_emb = self.hgt.get_edge_embedding(hetero_data)
        gat_emb = self.gat.get_embedding(x_num, edge_index_knn)
        fused = torch.cat([hgt_emb, gat_emb], dim=-1)
        out = self.head(fused).squeeze(-1)
        return out
        
    def get_fused_embedding(self, hetero_data, x_num, edge_index_knn):
        hgt_emb = self.hgt.get_edge_embedding(hetero_data)
        gat_emb = self.gat.get_embedding(x_num, edge_index_knn)
        return torch.cat([hgt_emb, gat_emb], dim=-1)

# -------------------------------------------------------------
# 5. Traditional ML Baseline Constructors with Eval Logging
# -------------------------------------------------------------
def train_catboost_with_loss(X_train, y_train, X_test, y_test, iterations=300, random_state=42):
    """Selected Model 5 (A4): CatBoost with iteration evaluation logging"""
    cb = CatBoostRegressor(
        iterations=iterations,
        learning_rate=0.05,
        depth=8,
        random_seed=random_state,
        verbose=0,
        thread_count=-1
    )
    cb.fit(X_train, y_train, eval_set=(X_test, y_test), verbose=False)
    preds = cb.predict(X_test)
    eval_metrics = cb.get_evals_result()
    train_loss = eval_metrics['learn']['RMSE'] if 'learn' in eval_metrics else []
    test_loss = eval_metrics['validation']['RMSE'] if 'validation' in eval_metrics else []
    return cb, preds, train_loss, test_loss

def train_lightgbm_with_loss(X_train, y_train, X_test, y_test, n_estimators=250, random_state=42):
    """Selected Model 6 (A5): LightGBM with iteration evaluation logging"""
    lgb_model = lgb.LGBMRegressor(
        n_estimators=n_estimators,
        learning_rate=0.05,
        num_leaves=63,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=random_state,
        n_jobs=-1,
        verbose=-1
    )
    evals_result = {}
    lgb_model.fit(
        X_train, y_train,
        eval_set=[(X_train, y_train), (X_test, y_test)],
        eval_names=['train', 'valid'],
        eval_metric='rmse'
    )
    preds = lgb_model.predict(X_test)
    # Collect loss history (RMSE)
    train_loss = lgb_model.evals_result_['train']['rmse'] if hasattr(lgb_model, 'evals_result_') and 'rmse' in lgb_model.evals_result_['train'] else (
        lgb_model.evals_result_['train']['l2'] if hasattr(lgb_model, 'evals_result_') else []
    )
    test_loss = lgb_model.evals_result_['valid']['rmse'] if hasattr(lgb_model, 'evals_result_') and 'rmse' in lgb_model.evals_result_['valid'] else (
        lgb_model.evals_result_['valid']['l2'] if hasattr(lgb_model, 'evals_result_') else []
    )
    return lgb_model, preds, train_loss, test_loss

def train_xgboost_with_loss(X_train, y_train, X_test, y_test, n_estimators=250, random_state=42):
    """Selected Model 7 (A3): XGBoost with iteration evaluation logging"""
    xgb_model = xgb.XGBRegressor(
        n_estimators=n_estimators,
        learning_rate=0.05,
        max_depth=8,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=random_state,
        n_jobs=-1,
        tree_method='hist'
    )
    xgb_model.fit(
        X_train, y_train,
        eval_set=[(X_train, y_train), (X_test, y_test)],
        verbose=False
    )
    preds = xgb_model.predict(X_test)
    evals = xgb_model.evals_result()
    train_loss = evals['validation_0']['rmse']
    test_loss = evals['validation_1']['rmse']
    return xgb_model, preds, train_loss, test_loss

# -------------------------------------------------------------
# 6. Hybrid Boosted Head Constructor with Loss Tracking
# -------------------------------------------------------------
def train_hybrid_xgboost_head(emb_train, X_raw_train, y_train, emb_test, X_raw_test, y_test, n_estimators=250, random_state=42):
    """
    Fits XGBoost head over fused representations (Embeddings + Raw Tabular Features)
    used in H7, H8 (Primary Candidate), and H10 (Full Research Architecture).
    """
    X_fused_train = np.hstack([emb_train, X_raw_train])
    X_fused_test = np.hstack([emb_test, X_raw_test])
    
    model = xgb.XGBRegressor(
        n_estimators=n_estimators,
        learning_rate=0.05,
        max_depth=8,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=random_state,
        n_jobs=-1,
        tree_method='hist'
    )
    model.fit(
        X_fused_train, y_train,
        eval_set=[(X_fused_train, y_train), (X_fused_test, y_test)],
        verbose=False
    )
    preds = model.predict(X_fused_test)
    evals = model.evals_result()
    train_loss = evals['validation_0']['rmse']
    test_loss = evals['validation_1']['rmse']
    return model, preds, train_loss, test_loss
