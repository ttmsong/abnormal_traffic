"""
Feature Engineering Module
===========================

Handles feature selection, normalization, and transformation
for network traffic data.
"""

import pandas as pd
import numpy as np
from typing import List, Tuple, Optional, Dict, Any
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from sklearn.feature_selection import VarianceThreshold, SelectKBest, f_classif
from sklearn.model_selection import train_test_split
import joblib
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FeatureEngineer:
    """
    Performs feature engineering on network traffic data.
    """
    
    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize FeatureEngineer.
        
        Args:
            config: Configuration dictionary
        """
        self.config = config or {}
        self.scaler = None
        self.selected_features = None
        self.label_column = None
        self.feature_stats = {}
        
    def clean_data(self, df: pd.DataFrame, 
                   handle_missing: str = 'drop',
                   handle_infinite: str = 'clip') -> pd.DataFrame:
        """
        Clean data by handling missing and infinite values.
        
        Args:
            df: Input DataFrame
            handle_missing: How to handle missing values ('drop', 'mean', 'median', 'forward_fill')
            handle_infinite: How to handle infinite values ('clip', 'drop', 'replace_max')
            
        Returns:
            Cleaned DataFrame
        """
        df_clean = df.copy()
        
        logger.info(f"Original shape: {df_clean.shape}")
        logger.info(f"Missing values: {df_clean.isnull().sum().sum()}")
        
        # Handle infinite values first
        numeric_cols = df_clean.select_dtypes(include=[np.number]).columns
        
        for col in numeric_cols:
            if np.isinf(df_clean[col]).any():
                inf_count = np.isinf(df_clean[col]).sum()
                logger.info(f"  {col}: {inf_count} infinite values")
                
                if handle_infinite == 'clip':
                    # Replace inf with max/min finite values
                    finite_values = df_clean[col][np.isfinite(df_clean[col])]
                    if len(finite_values) > 0:
                        max_val = finite_values.max()
                        min_val = finite_values.min()
                        df_clean[col] = df_clean[col].replace([np.inf, -np.inf], [max_val, min_val])
                elif handle_infinite == 'drop':
                    df_clean = df_clean[np.isfinite(df_clean[col])]
                elif handle_infinite == 'replace_max':
                    df_clean[col] = df_clean[col].replace([np.inf, -np.inf], np.nan)
        
        # Handle missing values
        if handle_missing == 'drop':
            df_clean = df_clean.dropna()
        elif handle_missing == 'mean':
            for col in numeric_cols:
                if df_clean[col].isnull().any():
                    df_clean[col].fillna(df_clean[col].mean(), inplace=True)
        elif handle_missing == 'median':
            for col in numeric_cols:
                if df_clean[col].isnull().any():
                    df_clean[col].fillna(df_clean[col].median(), inplace=True)
        elif handle_missing == 'forward_fill':
            df_clean = df_clean.fillna(method='ffill').fillna(method='bfill')
        
        logger.info(f"Cleaned shape: {df_clean.shape}")
        logger.info(f"Remaining missing values: {df_clean.isnull().sum().sum()}")
        
        return df_clean
    
    def remove_non_predictive_features(self, df: pd.DataFrame,
                                       exclude_features: Optional[List[str]] = None) -> pd.DataFrame:
        """
        Remove features that are not useful for prediction.
        
        Args:
            df: Input DataFrame
            exclude_features: List of column names to exclude
            
        Returns:
            DataFrame with features removed
        """
        if exclude_features is None:
            # Default features to exclude
            exclude_features = [
                'Flow ID', 'Source IP', 'Destination IP',
                'Source Port', 'Destination Port',
                'Timestamp', 'Flow Bytes/s', 'Flow Packets/s'
            ]
        
        # Case-insensitive matching
        cols_to_drop = []
        for col in df.columns:
            for exclude in exclude_features:
                if exclude.lower() in col.lower():
                    cols_to_drop.append(col)
                    break
        
        df_filtered = df.drop(columns=cols_to_drop, errors='ignore')
        logger.info(f"Removed {len(cols_to_drop)} non-predictive features")
        logger.info(f"Remaining features: {df_filtered.shape[1]}")
        
        return df_filtered
    
    def remove_constant_features(self, df: pd.DataFrame, threshold: float = 0.0) -> pd.DataFrame:
        """
        Remove features with zero or near-zero variance.
        
        Args:
            df: Input DataFrame
            threshold: Variance threshold (default: 0.0)
            
        Returns:
            DataFrame with constant features removed
        """
        # Only apply to numeric columns
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        non_numeric_cols = df.select_dtypes(exclude=[np.number]).columns
        
        if len(numeric_cols) == 0:
            return df
        
        selector = VarianceThreshold(threshold=threshold)
        selector.fit(df[numeric_cols])
        
        selected_cols = numeric_cols[selector.get_support()].tolist()
        removed_cols = set(numeric_cols) - set(selected_cols)
        
        logger.info(f"Removed {len(removed_cols)} constant/low-variance features")
        
        # Combine selected numeric columns with non-numeric columns
        final_cols = selected_cols + list(non_numeric_cols)
        return df[final_cols]
    
    def select_features_by_correlation(self, df: pd.DataFrame, 
                                       label_col: str,
                                       threshold: float = 0.05,
                                       max_features: Optional[int] = None) -> List[str]:
        """
        Select features based on correlation with label.
        
        Args:
            df: Input DataFrame
            label_col: Name of label column
            threshold: Minimum correlation threshold
            max_features: Maximum number of features to select
            
        Returns:
            List of selected feature names
        """
        # Encode labels as numeric
        labels_numeric = pd.factorize(df[label_col])[0]
        
        # Calculate correlation for numeric columns only
        numeric_cols = [col for col in df.columns if col != label_col 
                       and df[col].dtype in ['int64', 'float64']]
        
        correlations = {}
        for col in numeric_cols:
            try:
                corr = np.abs(np.corrcoef(df[col], labels_numeric)[0, 1])
                if not np.isnan(corr):
                    correlations[col] = corr
            except:
                continue
        
        # Sort by correlation
        sorted_features = sorted(correlations.items(), key=lambda x: x[1], reverse=True)
        
        # Filter by threshold
        selected = [feat for feat, corr in sorted_features if corr >= threshold]
        
        # Limit to max_features if specified
        if max_features:
            selected = selected[:max_features]
        
        logger.info(f"Selected {len(selected)} features by correlation (threshold={threshold})")
        
        return selected
    
    def normalize_features(self, df: pd.DataFrame, 
                          method: str = 'standard',
                          fit: bool = True) -> pd.DataFrame:
        """
        Normalize/standardize features.
        
        Args:
            df: Input DataFrame
            method: Normalization method ('standard', 'minmax', 'robust')
            fit: Whether to fit the scaler (True) or use existing (False)
            
        Returns:
            Normalized DataFrame
        """
        if fit:
            if method == 'standard':
                self.scaler = StandardScaler()
            elif method == 'minmax':
                self.scaler = MinMaxScaler()
            elif method == 'robust':
                self.scaler = RobustScaler()
            else:
                raise ValueError(f"Unknown normalization method: {method}")
            
            # Fit and transform
            df_normalized = pd.DataFrame(
                self.scaler.fit_transform(df),
                columns=df.columns,
                index=df.index
            )
            logger.info(f"Fitted and transformed data using {method} scaler")
        else:
            if self.scaler is None:
                raise ValueError("Scaler not fitted. Set fit=True first.")
            
            # Transform only
            df_normalized = pd.DataFrame(
                self.scaler.transform(df),
                columns=df.columns,
                index=df.index
            )
            logger.info(f"Transformed data using existing {method} scaler")
        
        return df_normalized
    
    def prepare_features_labels(self, df: pd.DataFrame, 
                               label_col: str,
                               normalize: bool = True,
                               normalization_method: str = 'standard') -> Tuple[pd.DataFrame, pd.Series]:
        """
        Prepare features and labels for model training.
        
        Args:
            df: Input DataFrame
            label_col: Name of label column
            normalize: Whether to normalize features
            normalization_method: Method for normalization
            
        Returns:
            Tuple of (features DataFrame, labels Series)
        """
        # Separate features and labels
        X = df.drop(columns=[label_col])
        y = df[label_col]
        
        # Store label column name
        self.label_column = label_col
        
        # Only keep numeric features
        X = X.select_dtypes(include=[np.number])
        
        logger.info(f"Features shape: {X.shape}")
        logger.info(f"Labels shape: {y.shape}")
        logger.info(f"Unique labels: {y.nunique()}")
        
        # Normalize if requested
        if normalize:
            X = self.normalize_features(X, method=normalization_method, fit=True)
        
        # Store selected features
        self.selected_features = X.columns.tolist()
        
        return X, y
    
    def create_binary_labels(self, y: pd.Series, normal_label: str = 'BENIGN') -> pd.Series:
        """
        Convert multi-class labels to binary (normal vs attack).
        
        Args:
            y: Label series
            normal_label: Label value for normal traffic
            
        Returns:
            Binary label series (0 = normal, 1 = attack)
        """
        # Handle case-insensitive matching
        y_binary = (y.str.strip().str.upper() != normal_label.upper()).astype(int)
        
        logger.info(f"Binary label distribution:")
        logger.info(f"  Normal (0): {(y_binary == 0).sum()}")
        logger.info(f"  Attack (1): {(y_binary == 1).sum()}")
        
        return y_binary
    
    def split_data(self, X: pd.DataFrame, y: pd.Series,
                   train_size: float = 0.7,
                   val_size: float = 0.15,
                   test_size: float = 0.15,
                   random_state: int = 42) -> Dict[str, Any]:
        """
        Split data into train, validation, and test sets.
        
        Args:
            X: Features DataFrame
            y: Labels Series
            train_size: Proportion for training set
            val_size: Proportion for validation set
            test_size: Proportion for test set
            random_state: Random seed
            
        Returns:
            Dictionary with train, val, and test splits
        """
        # Validate split sizes
        assert abs(train_size + val_size + test_size - 1.0) < 1e-5, "Split sizes must sum to 1.0"
        
        # First split: train and temp (val + test)
        X_train, X_temp, y_train, y_temp = train_test_split(
            X, y, test_size=(val_size + test_size), random_state=random_state, stratify=y
        )
        
        # Second split: val and test
        val_ratio = val_size / (val_size + test_size)
        X_val, X_test, y_val, y_test = train_test_split(
            X_temp, y_temp, test_size=(1 - val_ratio), random_state=random_state, stratify=y_temp
        )
        
        logger.info(f"Data split:")
        logger.info(f"  Train: {len(X_train)} samples ({len(X_train)/len(X)*100:.1f}%)")
        logger.info(f"  Val:   {len(X_val)} samples ({len(X_val)/len(X)*100:.1f}%)")
        logger.info(f"  Test:  {len(X_test)} samples ({len(X_test)/len(X)*100:.1f}%)")
        
        return {
            'X_train': X_train, 'y_train': y_train,
            'X_val': X_val, 'y_val': y_val,
            'X_test': X_test, 'y_test': y_test
        }
    
    def save_pipeline(self, save_dir: str):
        """
        Save preprocessing pipeline components.
        
        Args:
            save_dir: Directory to save pipeline
        """
        save_path = Path(save_dir)
        save_path.mkdir(parents=True, exist_ok=True)
        
        # Save scaler
        if self.scaler:
            joblib.dump(self.scaler, save_path / 'scaler.pkl')
            logger.info(f"Saved scaler to {save_path / 'scaler.pkl'}")
        
        # Save feature names
        if self.selected_features:
            with open(save_path / 'features.txt', 'w') as f:
                f.write('\n'.join(self.selected_features))
            logger.info(f"Saved feature names to {save_path / 'features.txt'}")
        
        # Save configuration
        config = {
            'label_column': self.label_column,
            'n_features': len(self.selected_features) if self.selected_features else 0,
            'scaler_type': type(self.scaler).__name__ if self.scaler else None
        }
        
        joblib.dump(config, save_path / 'config.pkl')
        logger.info(f"Saved config to {save_path / 'config.pkl'}")
    
    def load_pipeline(self, load_dir: str):
        """
        Load preprocessing pipeline components.
        
        Args:
            load_dir: Directory to load pipeline from
        """
        load_path = Path(load_dir)
        
        # Load scaler
        scaler_path = load_path / 'scaler.pkl'
        if scaler_path.exists():
            self.scaler = joblib.load(scaler_path)
            logger.info(f"Loaded scaler from {scaler_path}")
        
        # Load feature names
        features_path = load_path / 'features.txt'
        if features_path.exists():
            with open(features_path, 'r') as f:
                self.selected_features = [line.strip() for line in f]
            logger.info(f"Loaded {len(self.selected_features)} feature names")
        
        # Load configuration
        config_path = load_path / 'config.pkl'
        if config_path.exists():
            config = joblib.load(config_path)
            self.label_column = config.get('label_column')
            logger.info(f"Loaded config from {config_path}")


if __name__ == "__main__":
    # Example usage
    from data_loader import DataLoader
    
    # Load data
    loader = DataLoader("data/raw")
    df = loader.load_csv_files()
    
    # Get label column
    label_col = loader.identify_label_column()
    
    # Feature engineering
    engineer = FeatureEngineer()
    
    # Clean data
    df_clean = engineer.clean_data(df)
    
    # Remove non-predictive features
    df_filtered = engineer.remove_non_predictive_features(df_clean)
    
    # Prepare features and labels
    X, y = engineer.prepare_features_labels(df_filtered, label_col)
    
    # Create binary labels
    y_binary = engineer.create_binary_labels(y)
    
    # Split data
    data_splits = engineer.split_data(X, y_binary)
    
    print(f"\nPreprocessing complete!")
    print(f"Features: {X.shape[1]}")
    print(f"Samples: {X.shape[0]}")
