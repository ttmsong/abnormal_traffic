"""
Training Script for Autoencoder
================================

Train autoencoder model on CICIDS2017 dataset.
"""

import sys
import os
from pathlib import Path
import argparse
import yaml
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import json

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from models.autoencoder import AnomalyAutoencoder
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
    """
    Load preprocessed data.
    
    Args:
        processed_dir: Directory containing processed data
        
    Returns:
        Dictionary with data splits
    """
    processed_path = Path(processed_dir)
    
    logger.info(f"Loading processed data from {processed_path}")
    
    # Load splits
    X_train = pd.read_csv(processed_path / 'X_train.csv').values
    y_train = pd.read_csv(processed_path / 'y_train.csv').values.ravel()
    
    X_val = pd.read_csv(processed_path / 'X_val.csv').values
    y_val = pd.read_csv(processed_path / 'y_val.csv').values.ravel()
    
    X_test = pd.read_csv(processed_path / 'X_test.csv').values
    y_test = pd.read_csv(processed_path / 'y_test.csv').values.ravel()
    
    # Load metadata
    with open(processed_path / 'metadata.json', 'r') as f:
        metadata = json.load(f)
    
    logger.info(f"  Train: {len(X_train)} samples")
    logger.info(f"  Val: {len(X_val)} samples")
    logger.info(f"  Test: {len(X_test)} samples")
    logger.info(f"  Features: {X_train.shape[1]}")
    
    return {
        'X_train': X_train,
        'y_train': y_train,
        'X_val': X_val,
        'y_val': y_val,
        'X_test': X_test,
        'y_test': y_test,
        'metadata': metadata
    }


def filter_normal_traffic(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """
    Filter to keep only normal traffic (for training autoencoder).
    
    Args:
        X: Features
        y: Labels (0 = normal, 1 = anomaly)
        
    Returns:
        Filtered features (normal only)
    """
    normal_mask = (y == 0)
    X_normal = X[normal_mask]
    logger.info(f"Filtered to {len(X_normal)} normal samples (from {len(X)} total)")
    return X_normal


def plot_training_history(history, save_path: str):
    """
    Plot training history.
    
    Args:
        history: Training history
        save_path: Path to save plot
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Loss plot
    axes[0].plot(history.history['loss'], label='Train Loss')
    if 'val_loss' in history.history:
        axes[0].plot(history.history['val_loss'], label='Val Loss')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss (MSE)')
    axes[0].set_title('Training and Validation Loss')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # MAE plot
    axes[1].plot(history.history['mae'], label='Train MAE')
    if 'val_mae' in history.history:
        axes[1].plot(history.history['val_mae'], label='Val MAE')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('MAE')
    axes[1].set_title('Training and Validation MAE')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    logger.info(f"Saved training history plot to {save_path}")
    plt.close()


def plot_reconstruction_error_distribution(autoencoder, X_normal, X_all, y_all, save_path: str):
    """
    Plot distribution of reconstruction errors.
    
    Args:
        autoencoder: Trained autoencoder
        X_normal: Normal traffic samples
        X_all: All samples
        y_all: All labels
        save_path: Path to save plot
    """
    # Calculate errors
    errors_normal = autoencoder.calculate_reconstruction_error(X_normal)
    errors_all = autoencoder.calculate_reconstruction_error(X_all)
    errors_attacks = errors_all[y_all == 1]
    
    # Plot
    plt.figure(figsize=(12, 6))
    
    # Histogram
    bins = np.linspace(0, max(errors_normal.max(), errors_attacks.max()), 50)
    plt.hist(errors_normal, bins=bins, alpha=0.6, label='Normal Traffic', density=True)
    plt.hist(errors_attacks, bins=bins, alpha=0.6, label='Attack Traffic', density=True)
    
    # Threshold line
    if autoencoder.threshold is not None:
        plt.axvline(autoencoder.threshold, color='red', linestyle='--', 
                   linewidth=2, label=f'Threshold = {autoencoder.threshold:.6f}')
    
    plt.xlabel('Reconstruction Error')
    plt.ylabel('Density')
    plt.title('Distribution of Reconstruction Errors')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    logger.info(f"Saved error distribution plot to {save_path}")
    plt.close()


def main(args):
    """Main training pipeline."""
    
    logger.info("=" * 80)
    logger.info("AUTOENCODER TRAINING PIPELINE")
    logger.info("=" * 80)
    
    # Load configuration
    config = load_config(args.config)
    ae_config = config.get('autoencoder', {})
    data_config = config.get('data', {})
    
    # Load data
    processed_dir = data_config.get('processed_path', 'data/processed')
    data = load_processed_data(processed_dir)
    
    # Filter training data to normal traffic only
    logger.info("\nFiltering training data to normal traffic...")
    X_train_normal = filter_normal_traffic(data['X_train'], data['y_train'])
    
    # Also filter validation data (optional, for monitoring)
    X_val_normal = filter_normal_traffic(data['X_val'], data['y_val'])
    
    # Get input dimension
    input_dim = data['X_train'].shape[1]
    logger.info(f"\nInput dimension: {input_dim}")
    
    # Create autoencoder
    logger.info("\nCreating autoencoder model...")
    architecture = ae_config.get('architecture', {})
    training = ae_config.get('training', {})
    
    autoencoder = AnomalyAutoencoder(
        input_dim=input_dim,
        encoding_dims=architecture.get('encoding_dims', [64, 32, 16, 8]),
        latent_dim=architecture.get('latent_dim', 4),
        activation=architecture.get('activation', 'relu'),
        output_activation=architecture.get('output_activation', 'sigmoid'),
        learning_rate=training.get('learning_rate', 0.001)
    )
    
    # Print model summary
    if args.verbose:
        autoencoder.summary()
    
    # Train model
    logger.info("\nTraining autoencoder...")
    early_stopping_config = training.get('early_stopping', {})
    
    history = autoencoder.train(
        X_train_normal,
        X_val_normal if not args.no_validation else None,
        epochs=training.get('epochs', 100),
        batch_size=training.get('batch_size', 256),
        early_stopping=early_stopping_config.get('enabled', True),
        patience=early_stopping_config.get('patience', 10),
        min_delta=early_stopping_config.get('min_delta', 0.0001),
        verbose=1 if args.verbose else 0
    )
    
    # Set anomaly threshold
    logger.info("\nSetting anomaly threshold...")
    threshold_percentile = ae_config.get('anomaly_threshold', 0.95) * 100
    autoencoder.set_threshold(X_train_normal, percentile=threshold_percentile)
    
    # Evaluate on validation set
    logger.info("\nEvaluating on validation set...")
    val_metrics = autoencoder.evaluate(data['X_val'], data['y_val'])
    logger.info(f"Validation Metrics:")
    for metric, value in val_metrics.items():
        if isinstance(value, float):
            logger.info(f"  {metric}: {value:.4f}")
        else:
            logger.info(f"  {metric}: {value}")
    
    # Evaluate on test set
    logger.info("\nEvaluating on test set...")
    test_metrics = autoencoder.evaluate(data['X_test'], data['y_test'])
    logger.info(f"Test Metrics:")
    for metric, value in test_metrics.items():
        if isinstance(value, float):
            logger.info(f"  {metric}: {value:.4f}")
        else:
            logger.info(f"  {metric}: {value}")
    
    # Save model
    save_path = ae_config.get('save_path', 'models/autoencoder')
    logger.info(f"\nSaving model to {save_path}...")
    autoencoder.save(save_path)
    
    # Save metrics
    results_dir = Path('results')
    results_dir.mkdir(parents=True, exist_ok=True)
    
    metrics_data = {
        'validation': val_metrics,
        'test': test_metrics,
        'threshold': float(autoencoder.threshold)
    }
    
    with open(results_dir / 'autoencoder_metrics.json', 'w') as f:
        json.dump(metrics_data, f, indent=2)
    logger.info(f"Saved metrics to {results_dir / 'autoencoder_metrics.json'}")
    
    # Plot training history
    if args.plot:
        logger.info("\nGenerating plots...")
        plot_training_history(history, results_dir / 'training_history.png')
        
        # Plot reconstruction error distribution
        plot_reconstruction_error_distribution(
            autoencoder,
            X_train_normal,
            data['X_test'],
            data['y_test'],
            results_dir / 'error_distribution.png'
        )
    
    logger.info("\n" + "=" * 80)
    logger.info("TRAINING COMPLETE!")
    logger.info("=" * 80)
    logger.info(f"Model saved to: {save_path}")
    logger.info(f"Results saved to: {results_dir}")
    logger.info(f"\nTest Performance:")
    logger.info(f"  Accuracy: {test_metrics['accuracy']:.4f}")
    logger.info(f"  Precision: {test_metrics['precision']:.4f}")
    logger.info(f"  Recall: {test_metrics['recall']:.4f}")
    logger.info(f"  F1-Score: {test_metrics['f1_score']:.4f}")
    logger.info(f"  FPR: {test_metrics.get('fpr', 0):.4f}")
    
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Train Autoencoder for anomaly detection')
    parser.add_argument(
        '--config',
        type=str,
        default='config/config.yaml',
        help='Path to configuration file'
    )
    parser.add_argument(
        '--no-validation',
        action='store_true',
        help='Train without validation set'
    )
    parser.add_argument(
        '--plot',
        action='store_true',
        default=True,
        help='Generate training plots'
    )
    parser.add_argument(
        '--verbose',
        action='store_true',
        default=True,
        help='Verbose output'
    )
    
    args = parser.parse_args()
    
    exit_code = main(args)
    sys.exit(exit_code)
