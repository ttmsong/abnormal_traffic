"""
Unit Tests for Preprocessing Module
====================================

Pytest unit tests for data loading and feature engineering.
"""

import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import sys

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from preprocessing.data_loader import DataLoader
from preprocessing.feature_engineering import FeatureEngineer


@pytest.fixture
def sample_dataframe():
    """Create a sample DataFrame for testing."""
    data = {
        'Feature1': np.random.randn(100),
        'Feature2': np.random.randn(100),
        'Feature3': np.random.randn(100),
        'Flow ID': [f'flow_{i}' for i in range(100)],
        'Label': ['BENIGN'] * 80 + ['Attack'] * 20
    }
    return pd.DataFrame(data)


class TestDataLoader:
    """Test DataLoader class."""
    
    def test_identify_label_column(self, sample_dataframe, tmp_path):
        """Test label column identification."""
        # Save sample data
        csv_path = tmp_path / 'test.csv'
        sample_dataframe.to_csv(csv_path, index=False)
        
        loader = DataLoader(str(tmp_path))
        loader.load_csv_files('test.csv')
        
        label_col = loader.identify_label_column()
        assert label_col == 'Label'
    
    def test_split_normal_attack(self, sample_dataframe, tmp_path):
        """Test splitting normal and attack traffic."""
        csv_path = tmp_path / 'test.csv'
        sample_dataframe.to_csv(csv_path, index=False)
        
        loader = DataLoader(str(tmp_path))
        loader.load_csv_files('test.csv')
        
        normal_df, attack_df = loader.split_normal_attack('Label', 'BENIGN')
        
        assert len(normal_df) == 80
        assert len(attack_df) == 20
    
    def test_detect_problematic_columns(self, tmp_path):
        """Test detection of problematic columns."""
        data = {
            'AllMissing': [np.nan] * 100,
            'AllSame': [1] * 100,
            'HasInf': list(range(50)) + [np.inf] * 50,
            'Normal': np.random.randn(100)
        }
        df = pd.DataFrame(data)
        
        csv_path = tmp_path / 'test.csv'
        df.to_csv(csv_path, index=False)
        
        loader = DataLoader(str(tmp_path))
        loader.load_csv_files('test.csv')
        problems = loader.detect_problematic_columns()
        
        assert 'AllMissing' in problems['all_missing']
        assert 'AllSame' in problems['all_same']
        assert 'HasInf' in problems['infinite_values']


class TestFeatureEngineer:
    """Test FeatureEngineer class."""
    
    def test_clean_data_drop_missing(self, sample_dataframe):
        """Test cleaning data by dropping missing values."""
        # Add some missing values
        sample_dataframe.loc[0:5, 'Feature1'] = np.nan
        
        engineer = FeatureEngineer()
        df_clean = engineer.clean_data(sample_dataframe, handle_missing='drop')
        
        assert df_clean.isnull().sum().sum() == 0
        assert len(df_clean) < len(sample_dataframe)
    
    def test_clean_data_infinite(self):
        """Test handling infinite values."""
        data = {
            'Feature1': [1, 2, np.inf, 4, 5],
            'Feature2': [1, 2, 3, 4, 5]
        }
        df = pd.DataFrame(data)
        
        engineer = FeatureEngineer()
        df_clean = engineer.clean_data(df, handle_infinite='clip')
        
        assert not np.isinf(df_clean['Feature1']).any()
    
    def test_remove_constant_features(self):
        """Test removal of constant features."""
        data = {
            'Constant': [1] * 100,
            'Variable': np.random.randn(100),
            'Label': ['A'] * 100
        }
        df = pd.DataFrame(data)
        
        engineer = FeatureEngineer()
        df_filtered = engineer.remove_constant_features(df)
        
        assert 'Constant' not in df_filtered.columns
        assert 'Variable' in df_filtered.columns
    
    def test_prepare_features_labels(self, sample_dataframe):
        """Test feature and label preparation."""
        engineer = FeatureEngineer()
        X, y = engineer.prepare_features_labels(
            sample_dataframe,
            'Label',
            normalize=True
        )
        
        assert len(X) == len(sample_dataframe)
        assert len(y) == len(sample_dataframe)
        assert 'Label' not in X.columns
        assert engineer.scaler is not None
    
    def test_create_binary_labels(self):
        """Test binary label creation."""
        y = pd.Series(['BENIGN'] * 80 + ['Attack'] * 20)
        
        engineer = FeatureEngineer()
        y_binary = engineer.create_binary_labels(y, 'BENIGN')
        
        assert (y_binary == 0).sum() == 80
        assert (y_binary == 1).sum() == 20
    
    def test_split_data(self, sample_dataframe):
        """Test data splitting."""
        engineer = FeatureEngineer()
        X, y = engineer.prepare_features_labels(sample_dataframe, 'Label', normalize=False)
        y_binary = engineer.create_binary_labels(y)
        
        splits = engineer.split_data(X, y_binary, train_size=0.7, val_size=0.15, test_size=0.15)
        
        assert 'X_train' in splits
        assert 'X_val' in splits
        assert 'X_test' in splits
        
        total_samples = len(splits['X_train']) + len(splits['X_val']) + len(splits['X_test'])
        assert total_samples == len(X)
    
    def test_save_load_pipeline(self, sample_dataframe, tmp_path):
        """Test saving and loading pipeline."""
        engineer = FeatureEngineer()
        X, y = engineer.prepare_features_labels(sample_dataframe, 'Label', normalize=True)
        
        # Save pipeline
        save_dir = tmp_path / 'pipeline'
        engineer.save_pipeline(str(save_dir))
        
        # Load pipeline
        engineer2 = FeatureEngineer()
        engineer2.load_pipeline(str(save_dir))
        
        assert engineer2.scaler is not None
        assert engineer2.selected_features is not None
        assert len(engineer2.selected_features) == len(engineer.selected_features)


if __name__ == "__main__":
    pytest.main([__file__, '-v'])
