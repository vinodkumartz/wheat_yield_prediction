import torch
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from torch_geometric.data import Data, HeteroData

def build_knn_similarity_graph(X, y=None, k=5):
    """
    Constructs a k-NN observation similarity graph.
    """
    n_samples = len(X)
    print(f"[GraphBuilder] Building k-NN graph for {n_samples} nodes (k={k})...")
    
    nn = NearestNeighbors(n_neighbors=k+1, metric='euclidean', n_jobs=-1)
    nn.fit(X)
    distances, indices = nn.kneighbors(X)
    
    source_nodes = np.repeat(np.arange(n_samples), k)
    target_nodes = indices[:, 1:].flatten()
    
    edge_index = torch.tensor(np.array([source_nodes, target_nodes]), dtype=torch.long)
    x_tensor = torch.tensor(X, dtype=torch.float32)
    
    if y is not None:
        y_tensor = torch.tensor(y, dtype=torch.float32)
        data = Data(x=x_tensor, edge_index=edge_index, y=y_tensor)
    else:
        data = Data(x=x_tensor, edge_index=edge_index)
        
    print(f"[GraphBuilder] k-NN Graph constructed: {data.num_nodes} nodes, {data.num_edges} edges.")
    return data

def build_hetero_gxe_graph(df, numerical_cols, target_col='GRYLD'):
    """
    Constructs a Bipartite Genotype-Environment Heterogeneous Graph (HeteroData).
    Node types: 'genotype', 'environment', 'stage'
    Edge types:
      - ('genotype', 'evaluated_in', 'environment')
      - ('environment', 'hosts', 'genotype')
    """
    hetero = HeteroData()
    
    n_genotypes = df['Genotype_Code'].nunique()
    n_envs = df['Env_Code'].nunique()
    n_stages = df['Stage_Code'].nunique()
    
    # Node features: average trait profiles per entity
    g_feat = df.groupby('Genotype_Code')[numerical_cols].mean().reindex(np.arange(n_genotypes)).fillna(0).values
    hetero['genotype'].x = torch.tensor(g_feat, dtype=torch.float32)
    
    e_feat = df.groupby('Env_Code')[numerical_cols].mean().reindex(np.arange(n_envs)).fillna(0).values
    hetero['environment'].x = torch.tensor(e_feat, dtype=torch.float32)
    
    s_feat = df.groupby('Stage_Code')[numerical_cols].mean().reindex(np.arange(n_stages)).fillna(0).values
    hetero['stage'].x = torch.tensor(s_feat, dtype=torch.float32)
    
    # Edges: Genotype <-> Environment
    src = torch.tensor(df['Genotype_Code'].values, dtype=torch.long)
    dst = torch.tensor(df['Env_Code'].values, dtype=torch.long)
    
    hetero['genotype', 'evaluated_in', 'environment'].edge_index = torch.stack([src, dst], dim=0)
    hetero['environment', 'hosts', 'genotype'].edge_index = torch.stack([dst, src], dim=0)
    
    edge_attr = torch.tensor(df[numerical_cols].values, dtype=torch.float32)
    hetero['genotype', 'evaluated_in', 'environment'].edge_attr = edge_attr
    hetero['environment', 'hosts', 'genotype'].edge_attr = edge_attr
    
    if target_col in df.columns:
        edge_y = torch.tensor(df[target_col].values, dtype=torch.float32)
        hetero['genotype', 'evaluated_in', 'environment'].y = edge_y
        hetero['environment', 'hosts', 'genotype'].y = edge_y
        
    print(f"[GraphBuilder] Hetero GxE Graph: {n_genotypes} Genotypes, {n_envs} Envs, {hetero['genotype', 'evaluated_in', 'environment'].edge_index.shape[1]} Edges.")
    return hetero
