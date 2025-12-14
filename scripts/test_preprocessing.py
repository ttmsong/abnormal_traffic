"""
Quick Test Script for Preprocessing Pipeline
=============================================

Tests the preprocessing pipeline with sample data.
Use this to verify the pipeline works before running on full dataset.
"""

import sys
from pathlib import Path
import pandas as pd
import numpy as np

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from preprocessing.data_loader import DataLoader
from preprocessing.feature_engineering import FeatureEngineer


def create_sample_data(n_samples: int = 1000, n_features: int = 20) -> pd.DataFrame:
    """
    Create synthetic network traffic data for testing.
    
    Args:
        n_samples: Number of samples
        n_features: Number of features
        
    Returns:
        DataFrame with synthetic data
    """
    print(f"Creating synthetic data: {n_samples} samples, {n_features} features")
    
    # Generate random network traffic features
    data = {}
    
    # Flow-based features
    data['Flow Duration'] = np.random.exponential(100000, n_samples)
    data['Total Fwd Packets'] = np.random.poisson(50, n_samples)
    data['Total Backward Packets'] = np.random.poisson(30, n_samples)
    data['Total Length of Fwd Packets'] = np.random.exponential(5000, n_samples)
    data['Total Length of Bwd Packets'] = np.random.exponential(3000, n_samples)
    
    # Packet size features
    data['Fwd Packet Length Mean'] = np.random.normal(500, 200, n_samples)
    data['Fwd Packet Length Std'] = np.random.exponential(100, n_samples)
    data['Bwd Packet Length Mean'] = np.random.normal(400, 150, n_samples)
    data['Bwd Packet Length Std'] = np.random.exponential(80, n_samples)
    
    # Timing features
    data['Flow IAT Mean'] = np.random.exponential(1000, n_samples)
    data['Flow IAT Std'] = np.random.exponential(500, n_samples)
    data['Fwd IAT Total'] = np.random.exponential(50000, n_samples)
    data['Bwd IAT Total'] = np.random.exponential(30000, n_samples)
    
    # Flags
    data['FIN Flag Count'] = np.random.poisson(1, n_samples)
    data['SYN Flag Count'] = np.random.poisson(1, n_samples)
    data['RST Flag Count'] = np.random.poisson(0.1, n_samples)
    data['PSH Flag Count'] = np.random.poisson(5, n_samples)
    data['ACK Flag Count'] = np.random.poisson(20, n_samples)
    
    # Other features
    data['Active Mean'] = np.random.exponential(10000, n_samples)
    data['Idle Mean'] = np.random.exponential(50000, n_samples)
    
    # Create some attack samples (20% of data)
    n_attacks = int(n_samples * 0.2)
    labels = ['BENIGN'] * (n_samples - n_attacks) + ['DDoS'] * n_attacks
    np.random.shuffle(labels)
    data['Label'] = labels
    
    # Modify attack samples to have different characteristics
    df = pd.DataFrame(data)
    attack_mask = df['Label'] == 'DDoS'
    df.loc[attack_mask, 'Total Fwd Packets'] *= 3  # More packets
    df.loc[attack_mask, 'Flow Duration'] *= 0.5  # Shorter duration
    df.loc[attack_mask, 'SYN Flag Count'] *= 5  # More SYN flags
    
    # Add some missing and infinite values for testing
    df.loc[np.random.choice(df.index, 10), 'Flow IAT Mean'] = np.nan
    df.loc[np.random.choice(df.index, 5), 'Flow Duration'] = np.inf
    
    # Add some non-predictive columns
    df['Flow ID'] = [f'flow_{i}' for i in range(n_samples)]
    df['Source IP'] = [f'192.168.1.{np.random.randint(1, 255)}' for _ in range(n_samples)]
    df['Destination IP'] = [f'10.0.0.{np.random.randint(1, 255)}' for _ in range(n_samples)]
    
    return df


def test_data_loader():
    """Test DataLoader class."""
    print("\n" + "=" * 80)
    print("Testing DataLoader")
    print("=" * 80)
    
    # Create sample data and save
    df = create_sample_data(n_samples=1000)
    
    # Create temporary directory and save
    temp_dir = Path('data/samples')
    temp_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(temp_dir / 'test_data.csv', index=False)
    print(f"Saved test data to {temp_dir / 'test_data.csv'}")
    
    # Test loading
    loader = DataLoader(str(temp_dir))
    loaded_df = loader.load_csv_files('test_data.csv')
    
    # Get basic info
    info = loader.get_basic_info()
    print(f"\nDataset Info:")
    for key, value in info.items():
        if key != 'column_names':
            print(f"  {key}: {value}")
    
    # Identify label
    label_col = loader.identify_label_column()
    print(f"\nLabel column: {label_col}")
    
    # Get distribution
    loader.get_label_distribution(label_col)
    
    # Split normal/attack
    normal_df, attack_df = loader.split_normal_attack(label_col)
    
    # Detect problems
    problems = loader.detect_problematic_columns()
    print(f"\n[OK] DataLoader tests passed!")
    
    return loaded_df, label_col


def test_feature_engineering(df, label_col):
    """Test FeatureEngineer class."""
    print("\n" + "=" * 80)
    print("Testing FeatureEngineer")
    print("=" * 80)
    
    engineer = FeatureEngineer()
    
    # Test cleaning
    print("\n1. Testing data cleaning...")
    df_clean = engineer.clean_data(df, handle_missing='drop', handle_infinite='clip')
    print(f"   [OK] Shape after cleaning: {df_clean.shape}")
    
    # Test feature removal
    print("\n2. Testing feature removal...")
    df_filtered = engineer.remove_non_predictive_features(df_clean)
    print(f"   [OK] Shape after removing non-predictive: {df_filtered.shape}")
    
    df_filtered = engineer.remove_constant_features(df_filtered)
    print(f"   [OK] Shape after removing constants: {df_filtered.shape}")
    
    # Test feature preparation
    print("\n3. Testing feature preparation...")
    X, y = engineer.prepare_features_labels(df_filtered, label_col, normalize=True)
    print(f"   [OK] X shape: {X.shape}")
    print(f"   [OK] y shape: {y.shape}")
    
    # Test binary labels
    print("\n4. Testing binary label creation...")
    y_binary = engineer.create_binary_labels(y)
    print(f"   [OK] Binary labels created")
    print(f"   [OK] Normal: {(y_binary == 0).sum()}, Attack: {(y_binary == 1).sum()}")
    
    # Test data splitting
    print("\n5. Testing data splitting...")
    data_splits = engineer.split_data(X, y_binary)
    print(f"   [OK] Train: {len(data_splits['X_train'])} samples")
    print(f"   [OK] Val: {len(data_splits['X_val'])} samples")
    print(f"   [OK] Test: {len(data_splits['X_test'])} samples")
    
    # Test saving/loading
    print("\n6. Testing pipeline save/load...")
    save_dir = 'data/samples/pipeline_test'
    engineer.save_pipeline(save_dir)
    print(f"   [OK] Pipeline saved to {save_dir}")
    
    engineer2 = FeatureEngineer()
    engineer2.load_pipeline(save_dir)
    print(f"   [OK] Pipeline loaded successfully")
    
    print(f"\n[OK] FeatureEngineer tests passed!")
    
    return data_splits


def main():
    """Run all tests."""
    print("\n" + "=" * 80)
    print("PREPROCESSING PIPELINE TEST")
    print("=" * 80)
    
    try:
        # Test DataLoader
        df, label_col = test_data_loader()
        
        # Test FeatureEngineer
        data_splits = test_feature_engineering(df, label_col)
        
        print("\n" + "=" * 80)
        print("ALL TESTS PASSED!")
        print("=" * 80)
        print("\nThe preprocessing pipeline is working correctly.")
        print("You can now run it on the full CICIDS2017 dataset.")
        print("\nNext steps:")
        print("1. Download CICIDS2017 dataset to data/raw/")
        print("2. Run: python scripts/preprocess_data.py")
        
        return 0
        
    except Exception as e:
        print(f"\n[FAILED] TEST FAILED: {str(e)}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)
