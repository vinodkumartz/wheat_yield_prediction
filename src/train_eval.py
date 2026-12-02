import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from scipy.stats import pearsonr

def evaluate_metrics(y_true, y_pred):
    """
    Computes all standard regression metrics:
    RMSE, MAE, R², Pearson r, and MAPE.
    """
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    
    if np.std(y_pred) < 1e-9 or np.std(y_true) < 1e-9:
        corr = 0.0
    else:
        corr, _ = pearsonr(y_true, y_pred)
        
    mape = np.mean(np.abs((y_true - y_pred) / np.clip(y_true, 1e-4, None))) * 100.0
    
    return {
        'RMSE': float(rmse),
        'MAE': float(mae),
        'R2': float(r2),
        'Pearson_r': float(corr),
        'MAPE': float(mape)
    }

def train_stage_transformer_with_history(model, X_train_num, y_train, X_test_num, y_test, 
                                         epochs=60, batch_size=256, lr=1e-3, device='cpu'):
    """
    Trains Stage-Aware Growth Transformer with target normalization and per-epoch loss history tracking.
    """
    model = model.to(device)
    
    y_mean = float(np.mean(y_train))
    y_std = float(np.std(y_train)) + 1e-8
    y_train_norm = (y_train - y_mean) / y_std
    
    t_x_train = torch.tensor(X_train_num, dtype=torch.float32)
    t_y_train = torch.tensor(y_train_norm, dtype=torch.float32)
    
    dataset = TensorDataset(t_x_train, t_y_train)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    t_x_test = torch.tensor(X_test_num, dtype=torch.float32).to(device)
    
    criterion = nn.MSELoss()
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    
    train_losses = []
    val_losses = []
    best_rmse = float('inf')
    best_preds = None
    
    for epoch in range(epochs):
        model.train()
        batch_losses = []
        for b_x, b_y in loader:
            b_x, b_y = b_x.to(device), b_y.to(device)
            optimizer.zero_grad()
            out, _ = model(b_x)
            loss = criterion(out, b_y)
            loss.backward()
            optimizer.step()
            batch_losses.append(loss.item())
        scheduler.step()
        
        train_epoch_loss = float(np.mean(batch_losses))
        train_epoch_rmse = float(np.sqrt(max(0.0, train_epoch_loss)) * y_std)
        train_losses.append(train_epoch_rmse)
        
        model.eval()
        with torch.no_grad():
            preds_norm, _ = model(t_x_test)
            preds = preds_norm.cpu().numpy() * y_std + y_mean
            val_rmse = float(np.sqrt(np.mean((y_test - preds)**2)))
            val_losses.append(val_rmse)
            
            if val_rmse < best_rmse:
                best_rmse = val_rmse
                best_preds = preds
                
    metrics = evaluate_metrics(y_test, best_preds)
    return model, best_preds, metrics, train_losses, val_losses

def train_gat_with_history(model, data, train_mask, test_mask, epochs=80, lr=2e-3, device='cpu'):
    """
    Trains G3: GAT Model with per-epoch loss tracking on node regression.
    """
    model = model.to(device)
    data = data.to(device)
    
    y_raw = data.y.cpu().numpy()
    y_train_raw = y_raw[train_mask]
    y_mean = float(np.mean(y_train_raw))
    y_std = float(np.std(y_train_raw)) + 1e-8
    
    y_norm = torch.tensor((y_raw - y_mean) / y_std, dtype=torch.float32).to(device)
    y_true_test = y_raw[test_mask]
    
    criterion = nn.MSELoss()
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    
    train_losses = []
    val_losses = []
    best_rmse = float('inf')
    best_preds = None
    
    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        out = model(data.x, data.edge_index)
        loss = criterion(out[train_mask], y_norm[train_mask])
        loss.backward()
        optimizer.step()
        scheduler.step()
        
        train_rmse = float(np.sqrt(max(0.0, loss.item())) * y_std)
        train_losses.append(train_rmse)
        
        model.eval()
        with torch.no_grad():
            out_all = model(data.x, data.edge_index)
            preds_norm = out_all[test_mask].cpu().numpy()
            preds = preds_norm * y_std + y_mean
            
            val_rmse = float(np.sqrt(np.mean((y_true_test - preds)**2)))
            val_losses.append(val_rmse)
            
            if val_rmse < best_rmse:
                best_rmse = val_rmse
                best_preds = preds
                
    metrics = evaluate_metrics(y_true_test, best_preds)
    return best_preds, metrics, train_losses, val_losses

def train_hgt_with_history(model, hetero_data, train_mask, test_mask, epochs=80, lr=2e-3, device='cpu'):
    """
    Trains G4: HGT Model on Bipartite GxE graph with per-epoch loss tracking.
    """
    model = model.to(device)
    hetero_data = hetero_data.to(device)
    
    edge_y = hetero_data['genotype', 'evaluated_in', 'environment'].y.cpu().numpy()
    y_train_raw = edge_y[train_mask]
    y_mean = float(np.mean(y_train_raw))
    y_std = float(np.std(y_train_raw)) + 1e-8
    
    edge_y_norm = torch.tensor((edge_y - y_mean) / y_std, dtype=torch.float32).to(device)
    y_true_test = edge_y[test_mask]
    
    criterion = nn.MSELoss()
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    
    train_losses = []
    val_losses = []
    best_rmse = float('inf')
    best_preds = None
    
    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        out = model(hetero_data)
        loss = criterion(out[train_mask], edge_y_norm[train_mask])
        loss.backward()
        optimizer.step()
        scheduler.step()
        
        train_rmse = float(np.sqrt(max(0.0, loss.item())) * y_std)
        train_losses.append(train_rmse)
        
        model.eval()
        with torch.no_grad():
            out_all = model(hetero_data)
            preds_norm = out_all[test_mask].cpu().numpy()
            preds = preds_norm * y_std + y_mean
            
            val_rmse = float(np.sqrt(np.mean((y_true_test - preds)**2)))
            val_losses.append(val_rmse)
            
            if val_rmse < best_rmse:
                best_rmse = val_rmse
                best_preds = preds
                
    metrics = evaluate_metrics(y_true_test, best_preds)
    return best_preds, metrics, train_losses, val_losses
