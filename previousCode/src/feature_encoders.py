import torch
import torch.nn as nn
import torch.nn.functional as F

class GroupFeatureEncoder(nn.Module):
    """
    Implements Section 19 & 35 of Master Blueprint:
    Dedicated neural encoders for each domain feature group + entity embeddings.
    """
    def __init__(self, n_envs=24, n_genotypes=520, n_stages=6, emb_dim=32, group_dim=32):
        super(GroupFeatureEncoder, self).__init__()
        
        # Categorical Entity Embeddings
        self.env_emb = nn.Embedding(n_envs + 5, emb_dim)
        self.genotype_emb = nn.Embedding(n_genotypes + 5, emb_dim)
        self.stage_emb = nn.Embedding(n_stages + 5, emb_dim // 2)
        
        # Group 1: Environment (6 features)
        self.enc_env = nn.Sequential(
            nn.Linear(6, group_dim),
            nn.BatchNorm1d(group_dim),
            nn.ReLU(),
            nn.Dropout(0.1)
        )
        
        # Group 2: Phenology (4 features)
        self.enc_pheno = nn.Sequential(
            nn.Linear(4, group_dim),
            nn.BatchNorm1d(group_dim),
            nn.ReLU(),
            nn.Dropout(0.1)
        )
        
        # Group 3: Plant Morphology (PH - 1 feature)
        self.enc_plant = nn.Sequential(
            nn.Linear(1, group_dim // 2),
            nn.BatchNorm1d(group_dim // 2),
            nn.ReLU()
        )
        
        # Group 4: Grain Characteristics (TGW - 1 feature)
        self.enc_grain = nn.Sequential(
            nn.Linear(1, group_dim // 2),
            nn.BatchNorm1d(group_dim // 2),
            nn.ReLU()
        )
        
        # Group 5: Vegetation / NDVI (5 features)
        self.enc_ndvi = nn.Sequential(
            nn.Linear(5, group_dim),
            nn.BatchNorm1d(group_dim),
            nn.ReLU(),
            nn.Dropout(0.1)
        )
        
        # Group 6: Canopy Temperature (4 features)
        self.enc_ct = nn.Sequential(
            nn.Linear(4, group_dim),
            nn.BatchNorm1d(group_dim),
            nn.ReLU(),
            nn.Dropout(0.1)
        )
        
        # Total concatenated dimension
        self.total_dim = (emb_dim + emb_dim + emb_dim // 2) + (group_dim * 4 + (group_dim // 2) * 2)
        
        # Fusion Projection
        self.fusion = nn.Sequential(
            nn.Linear(self.total_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.1)
        )
        
    def forward(self, x_num, x_cat):
        """
        x_num: Tensor of shape (batch, 21)
          - [0:6] Env features
          - [6:10] Pheno features
          - [10:11] Plant (PH)
          - [11:12] Grain (TGW)
          - [12:17] NDVI (5 stages)
          - [17:21] CT (4 stages)
        x_cat: Tensor of shape (batch, 3) -> [env_code, genotype_code, stage_code]
        """
        # Entity embeddings
        e_emb = self.env_emb(x_cat[:, 0].long())
        g_emb = self.genotype_emb(x_cat[:, 1].long())
        s_emb = self.stage_emb(x_cat[:, 2].long())
        
        # Group representations
        h_env = self.enc_env(x_num[:, 0:6])
        h_pheno = self.enc_pheno(x_num[:, 6:10])
        h_plant = self.enc_plant(x_num[:, 10:11])
        h_grain = self.enc_grain(x_num[:, 11:12])
        h_ndvi = self.enc_ndvi(x_num[:, 12:17])
        h_ct = self.enc_ct(x_num[:, 17:21])
        
        # Concat all
        concat_feat = torch.cat([e_emb, g_emb, s_emb, h_env, h_pheno, h_plant, h_grain, h_ndvi, h_ct], dim=-1)
        fused = self.fusion(concat_feat)
        return fused, concat_feat
