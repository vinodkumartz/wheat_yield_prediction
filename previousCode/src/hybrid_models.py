import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import xgboost as xgb

from experiment_2.src.feature_encoders import GroupFeatureEncoder
from experiment_2.src.neural_models import StageAwareTransformer
from experiment_2.src.gnn_models import GATModel, GraphSAGEModel, HGTModel

class GNN_MLP_Hybrid(nn.Module):
    """
    Architecture H1 — GNN + MLP (Section 20)
    Fuses Graph Representation with Raw Feature Representation before MLP prediction.
    """
    def __init__(self, in_channels, graph_emb_dim=64, n_envs=24, n_genotypes=520, n_stages=6, dropout=0.1):
        super(GNN_MLP_Hybrid, self).__init__()
        self.feature_encoder = GroupFeatureEncoder(n_envs=n_envs, n_genotypes=n_genotypes, n_stages=n_stages)
        self.gnn = GraphSAGEModel(in_channels=in_channels, hidden_channels=128, dropout=dropout)
        
        # Fusion: 128 (feature_encoder) + 64 (graph_emb) = 192
        self.head = nn.Sequential(
            nn.Linear(128 + graph_emb_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )
        
    def forward(self, x_num, x_cat, edge_index):
        feat_emb, _ = self.feature_encoder(x_num, x_cat)
        # Graph embedding using raw numerical features
        graph_emb = self.gnn.get_embedding(x_num, edge_index)
        
        fused = torch.cat([feat_emb, graph_emb], dim=-1)
        out = self.head(fused).squeeze(-1)
        return out

class GAT_Transformer_Hybrid(nn.Module):
    """
    Architecture H5 — GAT + Stage Transformer (Section 24)
    Fuses Relational GAT Embedding with Stage Growth Dynamics Transformer Embedding.
    """
    def __init__(self, in_channels, d_model=64, dropout=0.1):
        super(GAT_Transformer_Hybrid, self).__init__()
        self.gat = GATModel(in_channels=in_channels, hidden_channels=64, heads=4, dropout=dropout)
        self.transformer = StageAwareTransformer(d_model=d_model, nhead=4, num_layers=2, dropout=dropout)
        
        # Fusion: 64 (GAT) + 64 (Transformer) = 128
        self.head = nn.Sequential(
            nn.Linear(64 + d_model, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )
        
    def forward(self, x_num, edge_index):
        gat_emb = self.gat.get_embedding(x_num, edge_index)
        stage_emb = self.transformer(x_num)
        
        fused = torch.cat([gat_emb, stage_emb], dim=-1)
        out = self.head(fused).squeeze(-1)
        return out
        
    def get_fused_embedding(self, x_num, edge_index):
        gat_emb = self.gat.get_embedding(x_num, edge_index)
        stage_emb = self.transformer(x_num)
        return torch.cat([gat_emb, stage_emb], dim=-1)

class HGT_Transformer_Hybrid(nn.Module):
    """
    Architecture H6 — HGT + Stage Transformer (Section 25)
    Fuses Bipartite GxE HGT Edge Embedding with Stage Transformer Embedding.
    """
    def __init__(self, in_dim_g, in_dim_e, edge_in_dim, d_model=64, hidden_dim=64, dropout=0.1):
        super(HGT_Transformer_Hybrid, self).__init__()
        self.hgt = HGTModel(in_dim_g, in_dim_e, edge_in_dim, hidden_dim=hidden_dim)
        self.transformer = StageAwareTransformer(d_model=d_model, nhead=4, num_layers=2, dropout=dropout)
        
        # Fusion: 128 (HGT edge emb) + 64 (Transformer) = 192
        self.head = nn.Sequential(
            nn.Linear(hidden_dim * 2 + d_model, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )
        
    def forward(self, hetero_data, x_num):
        hgt_emb = self.hgt.get_edge_embedding(hetero_data)
        stage_emb = self.transformer(x_num)
        
        fused = torch.cat([hgt_emb, stage_emb], dim=-1)
        out = self.head(fused).squeeze(-1)
        return out
        
    def get_fused_embedding(self, hetero_data, x_num):
        hgt_emb = self.hgt.get_edge_embedding(hetero_data)
        stage_emb = self.transformer(x_num)
        return torch.cat([hgt_emb, stage_emb], dim=-1)

class MultiGraph_GNN(nn.Module):
    """
    Architecture H9 — Multi-Graph GNN (Section 28)
    Fuses Genotype-Environment HGT Representation + Sample Similarity GAT Representation.
    """
    def __init__(self, in_dim_g, in_dim_e, edge_in_dim, in_channels_num, hidden_dim=64, dropout=0.1):
        super(MultiGraph_GNN, self).__init__()
        self.hgt = HGTModel(in_dim_g, in_dim_e, edge_in_dim, hidden_dim=hidden_dim)
        self.gat = GATModel(in_channels=in_channels_num, hidden_channels=64, heads=4, dropout=dropout)
        
        # Fusion: 128 (HGT) + 64 (GAT) = 192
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

# Helper function for GNN/Transformer + XGBoost Hybrid Heads (H2, H3, H4, H7, H8, H10)
def train_boosted_hybrid_head(embeddings_train, X_raw_train, y_train, embeddings_test, X_raw_test, random_state=42):
    """
    Combines learned deep embeddings with raw feature vectors and fits XGBoost.
    """
    X_fused_train = np.hstack([embeddings_train, X_raw_train])
    X_fused_test = np.hstack([embeddings_test, X_raw_test])
    
    model = xgb.XGBRegressor(
        n_estimators=250,
        learning_rate=0.05,
        max_depth=8,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=random_state,
        n_jobs=-1,
        tree_method='hist'
    )
    model.fit(X_fused_train, y_train)
    preds = model.predict(X_fused_test)
    return model, preds
