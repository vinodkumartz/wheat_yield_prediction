import numpy as np
from sklearn.linear_model import LinearRegression, Ridge, ElasticNet
from sklearn.ensemble import RandomForestRegressor
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostRegressor

def train_eval_statistical_baseline(y_train, y_test, strategy='mean'):
    """Architecture A0 — Statistical Baseline (Mean/Median)"""
    if strategy == 'mean':
        pred_val = np.mean(y_train)
    else:
        pred_val = np.median(y_train)
    y_pred = np.full_like(y_test, fill_value=pred_val)
    return y_pred

def train_eval_linear_models(X_train, y_train, X_test):
    """Architecture A1 — Linear Models (Linear Regression, Ridge, ElasticNet)"""
    # 1. Ordinary Least Squares
    lr = LinearRegression()
    lr.fit(X_train, y_train)
    lr_preds = lr.predict(X_test)
    
    # 2. Ridge Regression
    ridge = Ridge(alpha=1.0)
    ridge.fit(X_train, y_train)
    ridge_preds = ridge.predict(X_test)
    
    # 3. ElasticNet
    enet = ElasticNet(alpha=0.1, l1_ratio=0.5, random_state=42)
    enet.fit(X_train, y_train)
    enet_preds = enet.predict(X_test)
    
    return {
        'Linear Regression': (lr, lr_preds),
        'Ridge': (ridge, ridge_preds),
        'ElasticNet': (enet, enet_preds)
    }

def train_eval_random_forest(X_train, y_train, X_test, n_estimators=100, max_depth=16, random_state=42):
    """Architecture A2 — Random Forest"""
    rf = RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=random_state,
        n_jobs=-1
    )
    rf.fit(X_train, y_train)
    preds = rf.predict(X_test)
    return rf, preds

def train_eval_xgboost(X_train, y_train, X_test, random_state=42):
    """Architecture A3 — XGBoost"""
    xgb_model = xgb.XGBRegressor(
        n_estimators=250,
        learning_rate=0.05,
        max_depth=8,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=random_state,
        n_jobs=-1,
        tree_method='hist'
    )
    xgb_model.fit(X_train, y_train)
    preds = xgb_model.predict(X_test)
    return xgb_model, preds

def train_eval_catboost(X_train, y_train, X_test, random_state=42):
    """Architecture A4 — CatBoost"""
    cb_model = CatBoostRegressor(
        iterations=300,
        learning_rate=0.05,
        depth=8,
        random_seed=random_state,
        verbose=0,
        thread_count=-1
    )
    cb_model.fit(X_train, y_train)
    preds = cb_model.predict(X_test)
    return cb_model, preds

def train_eval_lightgbm(X_train, y_train, X_test, random_state=42):
    """Architecture A5 — LightGBM"""
    lgb_model = lgb.LGBMRegressor(
        n_estimators=250,
        learning_rate=0.05,
        num_leaves=63,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=random_state,
        n_jobs=-1,
        verbose=-1
    )
    lgb_model.fit(X_train, y_train)
    preds = lgb_model.predict(X_test)
    return lgb_model, preds
