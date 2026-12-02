import torch
import torch.nn as nn
import torch.nn.functional as F
from experiment_2.src.feature_encoders import GroupFeatureEncoder

class DeepMLPModel(nn.Module):
    """
    Architecture A6 — Deep MLP Baseline with Entity Embeddings & Group Encoders
    (Section 9 of Master Blueprint)
    """
    def __init__(self, n_envs=24, n_genotypes=520, n_stages=6, dropout=0.2):
        super(DeepMLPModel, self).__init__()
        self.encoder = GroupFeatureEncoder(n_envs=n_envs, n_genotypes=n_genotypes, n_stages=n_stages)
        
        # Dense layers: 256 -> 128 -> 64 -> 1
        self.mlp_head = nn.Sequential(
            nn.Linear(128, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1)
        )
        
    def forward(self, x_num, x_cat):
        fused, _ = self.encoder(x_num, x_cat)
        out = self.mlp_head(fused).squeeze(-1)
        return out
        
    def get_embedding(self, x_num, x_cat):
        fused, _ = self.encoder(x_num, x_cat)
        return fused

class StageAwareTransformer(nn.Module):
    """
    Architecture: Stage-Aware Growth Transformer
    (Section 18 of Master Blueprint)
    Models temporal canopy dynamics across 5 sequential growth stages:
    GC (Germination/Cover) -> H (Heading) -> A (Anthesis) -> GF (Grain Filling) -> M (Maturity)
    """
    def __init__(self, d_model=64, nhead=4, num_layers=2, dim_feedforward=128, dropout=0.1):
        super(StageAwareTransformer, self).__init__()
        self.d_model = d_model
        
        # Stage token project: (NDVI, CT) -> d_model
        self.stage_proj = nn.Linear(2, d_model)
        
        # Learnable Positional Encodings for 5 growth stages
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
        
        # Attentive pooling across stages
        self.attn_pool = nn.Sequential(
            nn.Linear(d_model, 1),
            nn.Softmax(dim=1)
        )
        
        # Optional regression head if used standalone
        self.head = nn.Sequential(
            nn.Linear(d_model, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )
        
    def forward(self, x_num, return_attn=False):
        """
        x_num contains:
          - NDVI: [12:17] -> GC, H, A, GF, M
          - CT:   [17:21] -> H, A, GF, M (GC canopy temp is 0/ambient baseline)
        """
        batch_size = x_num.size(0)
        
        # Build 5 stage tokens: [batch, 5, 2]
        ndvi = x_num[:, 12:17] # (batch, 5)
        ct = x_num[:, 17:21]   # (batch, 4)
        
        s1 = torch.stack([ndvi[:, 0], torch.zeros_like(ndvi[:, 0])], dim=-1) # GC
        s2 = torch.stack([ndvi[:, 1], ct[:, 0]], dim=-1)                      # H
        s3 = torch.stack([ndvi[:, 2], ct[:, 1]], dim=-1)                      # A
        s4 = torch.stack([ndvi[:, 3], ct[:, 2]], dim=-1)                      # GF
        s5 = torch.stack([ndvi[:, 4], ct[:, 3]], dim=-1)                      # M
        
        stages = torch.stack([s1, s2, s3, s4, s5], dim=1) # (batch, 5, 2)
        
        # Project to d_model and add pos encoding
        tokens = self.stage_proj(stages) + self.pos_emb # (batch, 5, d_model)
        
        # Pass through Transformer
        h = self.transformer_encoder(tokens) # (batch, 5, d_model)
        
        # Attentive pooling
        attn_weights = self.attn_pool(h) # (batch, 5, 1)
        pooled = torch.sum(h * attn_weights, dim=1) # (batch, d_model)
        
        if return_attn:
            return pooled, attn_weights
        return pooled
