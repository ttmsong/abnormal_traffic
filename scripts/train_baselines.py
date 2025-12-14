"""
Training Script for Baseline Models
====================================

Train baseline anomaly detection models on CICIDS2017 dataset.
"""

import sys
import os
from pathlib import Path
import argparse
import yaml
import numpy as np
import pandas as pd
import json
import time

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from models.baselines import (
    IsolationForestDetector,
    OneClassSVMDetector,
    LOFDetector
)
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


def load_processed_data(processed_dir: str) -> dict:
    """Load preprocessed data."""
    processed_path = Path(processed_dir)
    
    logger.info(f"Loading processed data from {processed_path}")
    
    X_train = pd.read_csv(processed_path / 'X_train.csv').values
    y_train = pd.read_csv(processed_path / 'y_train.csv').values.ravel()
    
    X_val = pd.read_csv(processed_path / 'X_val.csv').values
    y_val = pd.read_csv(processed_path / 'y_val.csv').values.ravel()
    
    X_test = pd.read_csv(processed_path / 'X_test.csv').values
    y_test = pd.read_csv(processed_path / 'y_test.csv').values.ravel()
    
    logger.info(f"  Train: {len(X_train)} samples")
    logger.info(f"  Val: {len(X_val)} samples")
    logger.info(f"  Test: {len(X_test)} samples")
    
    return {
        'X_train': X_train,
        'y_train': y_train,
        'X_val': X_val,
        'y_val': y_val,
        'X_test': X_test,
        'y_test': y_test
    }


def filter_normal_traffic(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Filter to keep only normal traffic."""
    normal_mask = (y == 0)
    X_normal = X[normal_mask]
    logger.info(f"Filtered to {len(X_normal)} normal samples (from {len(X)} total)")
    return X_normal


def train_isolation_forest(X_train_normal: np.ndarray, config: dict) -> IsolationForestDetector:
    """Train Isolation Forest model."""
    logger.info("\n" + "="*80)
    logger.info("Training Isolation Forest")
    logger.info("="*80)
    
    if_config = config.get('baselines', {}).get('isolation_forest', {})
    
    model = IsolationForestDetector(
        n_estimators=if_config.get('n_estimators', 100),
        contamination=if_config.get('contamination', 0.1),
        max_samples=if_config.get('max_samples', 'auto'),
        random_state=if_config.get('random_state', 42)
    )
    
    start_time = time.time()
    model.fit(X_train_normal)
    training_time = time.time() - start_time
    
    logger.info(f"Training time: {training_time:.2f} seconds")
    
    return model, training_time


def train_one_class_svm(X_train_normal: np.ndarray, config: dict, use_subset: bool = True) -> OneClassSVMDetector:
    """Train One-Class SVM model."""
    logger.info("\n" + "="*80)
    logger.info("Training One-Class SVM")
    logger.info("="*80)
    
    svm_config = config.get('baselines', {}).get('one_class_svm', {})
    
    # One-Class SVM can be very slow on large datasets
    # Use a subset for training if dataset is large
    if use_subset and len(X_train_normal) > 5000:
        logger.warning(f"Dataset has {len(X_train_normal)} samples")
        logger.warning("One-Class SVM is slow on large datasets")
        logger.warning("Using subset of 5000 samples for training")
        
        indices = np.random.choice(len(X_train_normal), 5000, replace=False)
        X_train_subset = X_train_normal[indices]
    else:
        X_train_subset = X_train_normal
    
    model = OneClassSVMDetector(
        kernel=svm_config.get('kernel', 'rbf'),
        gamma=svm_config.get('gamma', 'scale'),
        nu=svm_config.get('nu', 0.1)
    )
    
    start_time = time.time()
    model.fit(X_train_subset)
    training_time = time.time() - start_time
    
    logger.info(f"Training time: {training_time:.2f} seconds")
    
    return model, training_time


def train_lof(X_train_normal: np.ndarray, config: dict) -> LOFDetector:
    """Train Local Outlier Factor model."""
    logger.info("\n" + "="*80)
    logger.info("Training Local Outlier Factor (LOF)")
    logger.info("="*80)
    
    lof_config = config.get('baselines', {}).get('local_outlier_factor', {})
    
    model = LOFDetector(
        n_neighbors=lof_config.get('n_neighbors', 20),
        contamination=lof_config.get('contamination', 0.1),
        novelty=lof_config.get('novelty', True)
    )
    
    start_time = time.time()
    model.fit(X_train_normal)
    training_time = time.time() - start_time
    
    logger.info(f"Training time: {training_time:.2f} seconds")
    
    return model, training_time


def main(args):
    """Main training pipeline."""
    
    logger.info("=" * 80)
    logger.info("BASELINE MODELS TRAINING PIPELINE")
    logger.info("=" * 80)
    
    # Load configuration
    config = load_config(args.config)
    data_config = config.get('data', {})
    
    # Load data
    processed_dir = data_config.get('processed_path', 'data/processed')
    data = load_processed_data(processed_dir)
    
    # Filter to normal traffic for training
    logger.info("\nFiltering training data to normal traffic...")
    X_train_normal = filter_normal_traffic(data['X_train'], data['y_train'])
    
    # Storage for models and metrics
    models = {}
    metrics_all = {}
    training_times = {}
    
    # Train Isolation Forest
    if not args.skip_if:
        model, train_time = train_isolation_forest(X_train_normal, config)
        models['IsolationForest'] = model
        training_times['IsolationForest'] = train_time
        
        # Evaluate
        logger.info("Evaluating Isolation Forest...")
        val_metrics = model.evaluate(data['X_val'], data['y_val'])
        test_metrics = model.evaluate(data['X_test'], data['y_test'])
        
        metrics_all['IsolationForest'] = {
            'validation': val_metrics,
            'test': test_metrics,
            'training_time': train_time
        }
        
        logger.info(f"Test Metrics:")
        logger.info(f"  Accuracy: {test_metrics['accuracy']:.4f}")
        logger.info(f"  Precision: {test_metrics['precision']:.4f}")
        logger.info(f"  Recall: {test_metrics['recall']:.4f}")
        logger.info(f"  F1-Score: {test_metrics['f1_score']:.4f}")
        logger.info(f"  FPR: {test_metrics.get('fpr', 0):.4f}")
    
    # Train One-Class SVM
    if not args.skip_svm:
        model, train_time = train_one_class_svm(X_train_normal, config, use_subset=not args.svm_full)
        models['OneClassSVM'] = model
        training_times['OneClassSVM'] = train_time
        
        # Evaluate
        logger.info("Evaluating One-Class SVM...")
        val_metrics = model.evaluate(data['X_val'], data['y_val'])
        test_metrics = model.evaluate(data['X_test'], data['y_test'])
        
        metrics_all['OneClassSVM'] = {
            'validation': val_metrics,
            'test': test_metrics,
            'training_time': train_time
        }
        
        logger.info(f"Test Metrics:")
        logger.info(f"  Accuracy: {test_metrics['accuracy']:.4f}")
        logger.info(f"  Precision: {test_metrics['precision']:.4f}")
        logger.info(f"  Recall: {test_metrics['recall']:.4f}")
        logger.info(f"  F1-Score: {test_metrics['f1_score']:.4f}")
        logger.info(f"  FPR: {test_metrics.get('fpr', 0):.4f}")
    
    # Train LOF
    if not args.skip_lof:
        model, train_time = train_lof(X_train_normal, config)
        models['LOF'] = model
        training_times['LOF'] = train_time
        
        # Evaluate
        logger.info("Evaluating LOF...")
        val_metrics = model.evaluate(data['X_val'], data['y_val'])
        test_metrics = model.evaluate(data['X_test'], data['y_test'])
        
        metrics_all['LOF'] = {
            'validation': val_metrics,
            'test': test_metrics,
            'training_time': train_time
        }
        
        logger.info(f"Test Metrics:")
        logger.info(f"  Accuracy: {test_metrics['accuracy']:.4f}")
        logger.info(f"  Precision: {test_metrics['precision']:.4f}")
        logger.info(f"  Recall: {test_metrics['recall']:.4f}")
        logger.info(f"  F1-Score: {test_metrics['f1_score']:.4f}")
        logger.info(f"  FPR: {test_metrics.get('fpr', 0):.4f}")
    
    # Save models
    models_dir = Path('models/baselines')
    models_dir.mkdir(parents=True, exist_ok=True)
    
    for model_name, model in models.items():
        model_path = models_dir / f'{model_name.lower()}.pkl'
        model.save(str(model_path))
    
    # Save metrics
    results_dir = Path('results')
    results_dir.mkdir(parents=True, exist_ok=True)
    
    with open(results_dir / 'baseline_metrics.json', 'w') as f:
        json.dump(metrics_all, f, indent=2)
    
    logger.info(f"\nSaved metrics to {results_dir / 'baseline_metrics.json'}")
    
    # Summary
    logger.info("\n" + "=" * 80)
    logger.info("TRAINING COMPLETE!")
    logger.info("=" * 80)
    logger.info("\nSummary:")
    logger.info(f"{'Model':<20} {'Accuracy':<12} {'Precision':<12} {'Recall':<12} {'F1':<12} {'FPR':<12} {'Time(s)':<10}")
    logger.info("-" * 100)
    
    for model_name, metrics in metrics_all.items():
        test = metrics['test']
        logger.info(f"{model_name:<20} "
                   f"{test['accuracy']:<12.4f} "
                   f"{test['precision']:<12.4f} "
                   f"{test['recall']:<12.4f} "
                   f"{test['f1_score']:<12.4f} "
                   f"{test.get('fpr', 0):<12.4f} "
                   f"{metrics['training_time']:<10.2f}")
    
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Train baseline anomaly detection models')
    parser.add_argument(
        '--config',
        type=str,
        default='config/config.yaml',
        help='Path to configuration file'
    )
    parser.add_argument(
        '--skip-if',
        action='store_true',
        help='Skip Isolation Forest training'
    )
    parser.add_argument(
        '--skip-svm',
        action='store_true',
        help='Skip One-Class SVM training'
    )
    parser.add_argument(
        '--skip-lof',
        action='store_true',
        help='Skip LOF training'
    )
    parser.add_argument(
        '--svm-full',
        action='store_true',
        help='Train SVM on full dataset (slow)'
    )
    
    args = parser.parse_args()
    
    exit_code = main(args)
    sys.exit(exit_code)
