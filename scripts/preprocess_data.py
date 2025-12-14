"""
Data Preprocessing Script
==========================

Main script to preprocess CICIDS2017 dataset.
Handles loading, cleaning, feature engineering, and data splitting.
"""

import sys
import os
from pathlib import Path
import argparse
import yaml
import pandas as pd

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from preprocessing.data_loader import DataLoader
from preprocessing.feature_engineering import FeatureEngineer
import logging

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def load_config(config_path: str) -> dict:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def main(args):
    """Main preprocessing pipeline."""
    
    logger.info("=" * 80)
    logger.info("CICIDS2017 Data Preprocessing Pipeline")
    logger.info("=" * 80)
    
    # Load configuration
    config = load_config(args.config)
    data_config = config.get('data', {})
    preprocess_config = config.get('preprocessing', {})
    
    # Initialize components
    raw_path = data_config.get('raw_path', 'data/raw')
    processed_path = data_config.get('processed_path', 'data/processed')
    
    logger.info(f"\n1. Loading data from {raw_path}")
    loader = DataLoader(raw_path, config=data_config)
    
    try:
        # Load CSV files
        df = loader.load_csv_files()
        
        # Get basic info
        info = loader.get_basic_info()
        logger.info(f"\nDataset Statistics:")
        logger.info(f"  Total records: {info['total_records']:,}")
        logger.info(f"  Total features: {info['total_features']}")
        logger.info(f"  Memory usage: {info['memory_usage_mb']:.2f} MB")
        logger.info(f"  Missing values: {info['missing_values']:,}")
        logger.info(f"  Duplicate records: {info['duplicate_records']:,}")
        
        # Identify label column
        label_col = loader.identify_label_column()
        
        # Get label distribution
        distribution = loader.get_label_distribution(label_col)
        
        # Detect problematic columns
        logger.info(f"\n2. Detecting problematic columns")
        problems = loader.detect_problematic_columns()
        
        # Save sample of raw data
        if args.save_sample:
            sample_df = loader.sample_data(n_samples=10000)
            sample_path = Path(data_config.get('sample_path', 'data/samples'))
            sample_path.mkdir(parents=True, exist_ok=True)
            sample_df.to_csv(sample_path / 'raw_sample.csv', index=False)
            logger.info(f"Saved sample to {sample_path / 'raw_sample.csv'}")
        
        # Feature Engineering
        logger.info(f"\n3. Feature Engineering")
        engineer = FeatureEngineer(config=preprocess_config)
        
        # Clean data
        logger.info("  3.1. Cleaning data...")
        df_clean = engineer.clean_data(
            df,
            handle_missing=preprocess_config.get('handle_missing', 'drop'),
            handle_infinite=preprocess_config.get('handle_infinite', 'clip')
        )
        
        # Remove non-predictive features
        logger.info("  3.2. Removing non-predictive features...")
        exclude_features = preprocess_config.get('exclude_features', [])
        df_filtered = engineer.remove_non_predictive_features(df_clean, exclude_features)
        
        # Remove constant features
        logger.info("  3.3. Removing constant/low-variance features...")
        df_filtered = engineer.remove_constant_features(df_filtered)
        
        # Prepare features and labels
        logger.info("  3.4. Preparing features and labels...")
        X, y = engineer.prepare_features_labels(
            df_filtered,
            label_col,
            normalize=True,
            normalization_method=preprocess_config.get('normalization_method', 'standard')
        )
        
        # Create binary labels (normal vs attack)
        logger.info("  3.5. Creating binary labels...")
        y_binary = engineer.create_binary_labels(y)
        
        # Split data
        logger.info(f"\n4. Splitting data")
        data_splits = engineer.split_data(
            X, y_binary,
            train_size=data_config.get('train_split', 0.7),
            val_size=data_config.get('validation_split', 0.15),
            test_size=data_config.get('test_split', 0.15),
            random_state=data_config.get('random_seed', 42)
        )
        
        # Save processed data
        logger.info(f"\n5. Saving processed data to {processed_path}")
        processed_dir = Path(processed_path)
        processed_dir.mkdir(parents=True, exist_ok=True)
        
        # Save splits
        for split_name in ['train', 'val', 'test']:
            X_split = data_splits[f'X_{split_name}']
            y_split = data_splits[f'y_{split_name}']
            
            # Save as CSV
            X_split.to_csv(processed_dir / f'X_{split_name}.csv', index=False)
            y_split.to_csv(processed_dir / f'y_{split_name}.csv', index=False, header=['label'])
            
            logger.info(f"  Saved {split_name} set: {len(X_split)} samples")
        
        # Save preprocessing pipeline
        logger.info(f"\n6. Saving preprocessing pipeline")
        engineer.save_pipeline(processed_dir / 'pipeline')
        
        # Save metadata
        metadata = {
            'total_samples': len(df),
            'processed_samples': len(X),
            'n_features': X.shape[1],
            'feature_names': X.columns.tolist(),
            'label_column': label_col,
            'label_distribution': distribution.to_dict(),
            'train_samples': len(data_splits['X_train']),
            'val_samples': len(data_splits['X_val']),
            'test_samples': len(data_splits['X_test']),
        }
        
        import json
        with open(processed_dir / 'metadata.json', 'w') as f:
            json.dump(metadata, f, indent=2)
        
        logger.info(f"\n" + "=" * 80)
        logger.info("Preprocessing Complete!")
        logger.info("=" * 80)
        logger.info(f"Processed data saved to: {processed_dir}")
        logger.info(f"Total features: {X.shape[1]}")
        logger.info(f"Total samples: {len(X):,}")
        logger.info(f"  Train: {len(data_splits['X_train']):,}")
        logger.info(f"  Val:   {len(data_splits['X_val']):,}")
        logger.info(f"  Test:  {len(data_splits['X_test']):,}")
        
    except Exception as e:
        logger.error(f"Error during preprocessing: {str(e)}", exc_info=True)
        return 1
    
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Preprocess CICIDS2017 dataset')
    parser.add_argument(
        '--config',
        type=str,
        default='config/config.yaml',
        help='Path to configuration file'
    )
    parser.add_argument(
        '--save-sample',
        action='store_true',
        help='Save a sample of raw data for testing'
    )
    
    args = parser.parse_args()
    
    exit_code = main(args)
    sys.exit(exit_code)
