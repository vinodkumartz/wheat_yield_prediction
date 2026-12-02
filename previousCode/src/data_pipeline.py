import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split, KFold

class GRYLDDataPipeline:
    def __init__(self, data_path=r"D:\Rajeev_Sir\F1\data\Combined_data_weather.csv.xlsx"):
        self.data_path = data_path
        self.raw_df = None
        self.df = None
        
        # Exact Feature Groups from Master Architecture Blueprint
        self.group_environment = ['Temperature', 'Relative Humidity', 'Bright sunshine hours', 'Rainfall', 'Evaporation', 'Wind speed']
        self.group_phenology = ['DTB', 'DTHD', 'DAYSFL', 'DAYSMT']
        self.group_plant = ['PH']
        self.group_grain = ['TGW']
        self.group_ndvi = ['NDVI_GC', 'NDVI_H', 'NDVI_A', 'NDVI_GF', 'NDVI_M']
        self.group_ct = ['CT_H', 'CT_A', 'CT_GF', 'CT_M']
        
        self.categorical_cols = ['Environment', 'Genotypes', 'Stages']
        self.target_col = 'GRYLD'
        
        self.numerical_cols = (
            self.group_environment +
            self.group_phenology +
            self.group_plant +
            self.group_grain +
            self.group_ndvi +
            self.group_ct
        )
        
        self.env_encoder = LabelEncoder()
        self.genotype_encoder = LabelEncoder()
        self.stage_encoder = LabelEncoder()
        
        self.scaler = StandardScaler()
        self.y_scaler = StandardScaler()
        
    def load_and_preprocess(self):
        print(f"[DataPipeline] Loading raw dataset from: {self.data_path}")
        self.raw_df = pd.read_excel(self.data_path)
        self.df = self.raw_df.copy()
        
        # Clean whitespace in strings
        for col in self.categorical_cols:
            if col in self.df.columns:
                self.df[col] = self.df[col].astype(str).str.strip()
                
        # Fill missing values if any exist
        for col in self.numerical_cols:
            if col in self.df.columns:
                self.df[col] = pd.to_numeric(self.df[col], errors='coerce')
                self.df[col] = self.df[col].fillna(self.df[col].median())
                
        # Label Encoding for categoricals
        self.df['Env_Code'] = self.env_encoder.fit_transform(self.df['Environment'])
        self.df['Genotype_Code'] = self.genotype_encoder.fit_transform(self.df['Genotypes'])
        self.df['Stage_Code'] = self.stage_encoder.fit_transform(self.df['Stages'])
        
        self.n_envs = len(self.env_encoder.classes_)
        self.n_genotypes = len(self.genotype_encoder.classes_)
        self.n_stages = len(self.stage_encoder.classes_)
        
        print(f"[DataPipeline] Loaded {len(self.df)} rows, {len(self.df.columns)} columns.")
        print(f"  Environments: {self.n_envs}, Genotypes: {self.n_genotypes}, Stages: {self.n_stages}")
        print(f"  Numerical Features: {len(self.numerical_cols)}, Target: {self.target_col}")
        return self.df

    def get_train_test_split(self, test_size=0.2, random_state=42):
        """
        Returns strictly leakage-free train and test datasets.
        Scalers are fit ONLY on the training split.
        """
        if self.df is None:
            self.load_and_preprocess()
            
        train_df, test_df = train_test_split(self.df, test_size=test_size, random_state=random_state, shuffle=True)
        
        # Fit scaler ONLY on train numerical features
        X_train_num = self.scaler.fit_transform(train_df[self.numerical_cols].values)
        X_test_num = self.scaler.transform(test_df[self.numerical_cols].values)
        
        # Categorical codes
        cat_cols = ['Env_Code', 'Genotype_Code', 'Stage_Code']
        X_train_cat = train_df[cat_cols].values
        X_test_cat = test_df[cat_cols].values
        
        # Combined tabular features
        X_train = np.hstack([X_train_num, X_train_cat])
        X_test = np.hstack([X_test_num, X_test_cat])
        
        y_train = train_df[self.target_col].values
        y_test = test_df[self.target_col].values
        
        # Fit y_scaler on y_train
        y_train_scaled = self.y_scaler.fit_transform(y_train.reshape(-1, 1)).flatten()
        y_test_scaled = self.y_scaler.transform(y_test.reshape(-1, 1)).flatten()
        
        return {
            'train_df': train_df,
            'test_df': test_df,
            'X_train': X_train,
            'X_test': X_test,
            'X_train_num': X_train_num,
            'X_test_num': X_test_num,
            'X_train_cat': X_train_cat,
            'X_test_cat': X_test_cat,
            'y_train': y_train,
            'y_test': y_test,
            'y_train_scaled': y_train_scaled,
            'y_test_scaled': y_test_scaled,
            'feature_names': self.numerical_cols + cat_cols,
            'n_envs': self.n_envs,
            'n_genotypes': self.n_genotypes,
            'n_stages': self.n_stages
        }

if __name__ == "__main__":
    pipeline = GRYLDDataPipeline()
    data = pipeline.get_train_test_split()
    print("Train X shape:", data['X_train'].shape, "Test X shape:", data['X_test'].shape)
