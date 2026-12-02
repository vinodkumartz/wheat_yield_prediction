import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, SAGEConv, GATConv, HeteroConv

class GCNModel(nn.Module):
    """Architecture G1 — GCN (Section 10)"""
    def __init__(self, in_channels, hidden_channels=128, out_channels=1, dropout=0.1):
        super(GCNModel, self).__init__()
        self.lin_in = nn.Linear(in_channels, hidden_channels)
        self.conv1 = GCNConv(hidden_channels, hidden_channels)
        self.bn1 = nn.BatchNorm1d(hidden_channels)
        self.conv2 = GCNConv(hidden_channels, hidden_channels // 2)
        self.bn2 = nn.BatchNorm1d(hidden_channels // 2)
        self.dropout = nn.Dropout(dropout)
        
        self.fc = nn.Sequential(
            nn.Linear(hidden_channels // 2, 64),
            nn.ReLU(),
            nn.Linear(64, out_channels)
        )
        
    def forward(self, x, edge_index):
        h = F.relu(self.lin_in(x))
        x1 = self.conv1(h, edge_index)
        x1 = F.relu(self.bn1(x1)) + h
        x1 = self.dropout(x1)
        
        x2 = self.conv2(x1, edge_index)
        x2 = F.relu(self.bn2(x2))
        x2 = self.dropout(x2)
        
        out = self.fc(x2).squeeze(-1)
        return out
        
    def get_embedding(self, x, edge_index):
        h = F.relu(self.lin_in(x))
        x1 = self.conv1(h, edge_index)
        x1 = F.relu(self.bn1(x1)) + h
        x2 = self.conv2(x1, edge_index)
        x2 = F.relu(self.bn2(x2))
        return x2

class GraphSAGEModel(nn.Module):
    """Architecture G2 — GraphSAGE (Section 11)"""
    def __init__(self, in_channels, hidden_channels=128, out_channels=1, dropout=0.1):
        super(GraphSAGEModel, self).__init__()
        self.lin_in = nn.Linear(in_channels, hidden_channels)
        self.conv1 = SAGEConv(hidden_channels, hidden_channels, aggr='mean')
        self.bn1 = nn.BatchNorm1d(hidden_channels)
        self.conv2 = SAGEConv(hidden_channels, hidden_channels // 2, aggr='mean')
        self.bn2 = nn.BatchNorm1d(hidden_channels // 2)
        self.dropout = nn.Dropout(dropout)
        
        self.fc = nn.Sequential(
            nn.Linear(hidden_channels // 2, 64),
            nn.ReLU(),
            nn.Linear(64, out_channels)
        )
        
    def forward(self, x, edge_index):
        h = F.relu(self.lin_in(x))
        x1 = self.conv1(h, edge_index)
        x1 = F.relu(self.bn1(x1)) + h
        x1 = self.dropout(x1)
        
        x2 = self.conv2(x1, edge_index)
        x2 = F.relu(self.bn2(x2))
        x2 = self.dropout(x2)
        
        out = self.fc(x2).squeeze(-1)
        return out
        
    def get_embedding(self, x, edge_index):
        h = F.relu(self.lin_in(x))
        x1 = self.conv1(h, edge_index)
        x1 = F.relu(self.bn1(x1)) + h
        x2 = self.conv2(x1, edge_index)
        x2 = F.relu(self.bn2(x2))
        return x2

class GATModel(nn.Module):
    """Architecture G3 — GAT with Multi-Head Attention (Section 12)"""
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
        
    def forward(self, x, edge_index, return_attn=False):
        h = F.relu(self.lin_in(x))
        if return_attn:
            x1, (edge_idx_1, alpha_1) = self.conv1(h, edge_index, return_attention_weights=True)
        else:
            x1 = self.conv1(h, edge_index)
        x1 = F.elu(self.bn1(x1)) + h
        x1 = self.dropout(x1)
        
        x2 = self.conv2(x1, edge_index)
        x2 = F.elu(self.bn2(x2))
        x2 = self.dropout(x2)
        
        out = self.fc(x2).squeeze(-1)
        if return_attn:
            return out, (edge_idx_1, alpha_1)
        return out
        
    def get_embedding(self, x, edge_index):
        h = F.relu(self.lin_in(x))
        x1 = self.conv1(h, edge_index)
        x1 = F.elu(self.bn1(x1)) + h
        x2 = self.conv2(x1, edge_index)
        x2 = F.elu(self.bn2(x2))
        return x2

class HGTModel(nn.Module):
    """
    Architecture G4 — Heterogeneous Graph Transformer (Section 13)
    Learns node representations across Genotypes and Environments through HeteroConv.
    """
    def __init__(self, in_dim_g, in_dim_e, edge_in_dim, hidden_dim=64):
        super(HGTModel, self).__init__()
        self.g_lin = nn.Linear(in_dim_g, hidden_dim)
        self.e_lin = nn.Linear(in_dim_e, hidden_dim)
        
        # Bidirectional HeteroConv message passing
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
