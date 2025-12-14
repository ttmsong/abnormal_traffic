"""
Model Comparison Script
========================

Compare performance of all anomaly detection models:
- Autoencoder
- Isolation Forest
- One-Class SVM
- Local Outlier Factor
"""

import sys
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve, auc, precision_recall_curve
import argparse

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from models.autoencoder import AnomalyAutoencoder
from models.baselines import IsolationForestDetector, OneClassSVMDetector, LOFDetector
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (14, 10)


def load_processed_data(processed_dir: str) -> dict:
    """Load preprocessed test data."""
    processed_path = Path(processed_dir)
    
    X_test = pd.read_csv(processed_path / 'X_test.csv').values
    y_test = pd.read_csv(processed_path / 'y_test.csv').values.ravel()
    
    return {'X_test': X_test, 'y_test': y_test}


def load_models() -> dict:
    """Load all trained models."""
    models = {}
    
    # Load Autoencoder
    try:
        ae_path = Path('models/autoencoder')
        if ae_path.exists():
            models['Autoencoder'] = AnomalyAutoencoder.load(str(ae_path))
            logger.info("Loaded Autoencoder")
    except Exception as e:
        logger.warning(f"Could not load Autoencoder: {e}")
    
    # Load baseline models
    baselines_dir = Path('models/baselines')
    
    baseline_models = {
        'IsolationForest': 'isolationforest.pkl',
        'OneClassSVM': 'oneclasssvm.pkl',
        'LOF': 'lof.pkl'
    }
    
    for name, filename in baseline_models.items():
        try:
            filepath = baselines_dir / filename
            if filepath.exists():
                # Load based on model type
                if name == 'IsolationForest':
                    model = IsolationForestDetector()
                elif name == 'OneClassSVM':
                    model = OneClassSVMDetector()
                else:  # LOF
                    model = LOFDetector()
                
                model.load(str(filepath))
                models[name] = model
                logger.info(f"Loaded {name}")
        except Exception as e:
            logger.warning(f"Could not load {name}: {e}")
    
    return models


def load_metrics() -> dict:
    """Load saved metrics."""
    metrics = {}
    
    results_dir = Path('results')
    
    # Load Autoencoder metrics
    ae_metrics_path = results_dir / 'autoencoder_metrics.json'
    if ae_metrics_path.exists():
        with open(ae_metrics_path, 'r') as f:
            metrics['Autoencoder'] = json.load(f)
    
    # Load baseline metrics
    baseline_metrics_path = results_dir / 'baseline_metrics.json'
    if baseline_metrics_path.exists():
        with open(baseline_metrics_path, 'r') as f:
            baseline_data = json.load(f)
            metrics.update(baseline_data)
    
    return metrics


def create_comparison_table(metrics: dict) -> pd.DataFrame:
    """Create comparison table of all models."""
    data = []
    
    for model_name, model_metrics in metrics.items():
        test_metrics = model_metrics.get('test', {})
        
        row = {
            'Model': model_name,
            'Accuracy': test_metrics.get('accuracy', 0),
            'Precision': test_metrics.get('precision', 0),
            'Recall': test_metrics.get('recall', 0),
            'F1-Score': test_metrics.get('f1_score', 0),
            'ROC-AUC': test_metrics.get('roc_auc', 0),
            'FPR': test_metrics.get('fpr', 0),
            'Training Time (s)': model_metrics.get('training_time', 0)
        }
        data.append(row)
    
    df = pd.DataFrame(data)
    df = df.sort_values('F1-Score', ascending=False)
    
    return df


def plot_metrics_comparison(df: pd.DataFrame, save_path: str):
    """Plot comparison of key metrics."""
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle('Model Performance Comparison', fontsize=16, fontweight='bold')
    
    metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC', 'FPR']
    
    for idx, metric in enumerate(metrics):
        row = idx // 3
        col = idx % 3
        ax = axes[row, col]
        
        # Create bar plot
        bars = ax.bar(df['Model'], df[metric], alpha=0.7)
        
        # Color bars
        colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(bars)))
        for bar, color in zip(bars, colors):
            bar.set_color(color)
        
        ax.set_ylabel(metric, fontsize=12)
        ax.set_title(f'{metric} by Model', fontsize=12, fontweight='bold')
        ax.set_ylim(0, 1.0 if metric != 'FPR' else max(df[metric]) * 1.2)
        ax.grid(True, alpha=0.3, axis='y')
        
        # Rotate x labels
        ax.set_xticklabels(df['Model'], rotation=45, ha='right')
        
        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.3f}',
                   ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    logger.info(f"Saved metrics comparison to {save_path}")
    plt.close()


def plot_roc_curves(models: dict, X_test: np.ndarray, y_test: np.ndarray, save_path: str):
    """Plot ROC curves for all models."""
    plt.figure(figsize=(10, 8))
    
    colors = plt.cm.tab10(np.linspace(0, 1, len(models)))
    
    for (model_name, model), color in zip(models.items(), colors):
        try:
            # Get anomaly scores
            if hasattr(model, 'get_anomaly_scores'):
                scores = model.get_anomaly_scores(X_test)
            elif hasattr(model, 'score_samples'):
                scores = model.score_samples(X_test)
            else:
                continue
            
            # Calculate ROC curve
            fpr, tpr, _ = roc_curve(y_test, scores)
            roc_auc = auc(fpr, tpr)
            
            plt.plot(fpr, tpr, color=color, lw=2, 
                    label=f'{model_name} (AUC = {roc_auc:.3f})')
        except Exception as e:
            logger.warning(f"Could not plot ROC for {model_name}: {e}")
    
    # Plot diagonal
    plt.plot([0, 1], [0, 1], 'k--', lw=2, label='Random (AUC = 0.500)')
    
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title('ROC Curves - Model Comparison', fontsize=14, fontweight='bold')
    plt.legend(loc="lower right", fontsize=10)
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    logger.info(f"Saved ROC curves to {save_path}")
    plt.close()


def plot_training_time_comparison(df: pd.DataFrame, save_path: str):
    """Plot training time comparison."""
    plt.figure(figsize=(10, 6))
    
    bars = plt.barh(df['Model'], df['Training Time (s)'], alpha=0.7)
    
    # Color bars
    colors = plt.cm.plasma(np.linspace(0.3, 0.9, len(bars)))
    for bar, color in zip(bars, colors):
        bar.set_color(color)
    
    plt.xlabel('Training Time (seconds)', fontsize=12)
    plt.title('Training Time Comparison', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3, axis='x')
    
    # Add value labels
    for i, (bar, time) in enumerate(zip(bars, df['Training Time (s)'])):
        plt.text(time, i, f'  {time:.2f}s', va='center', fontsize=10)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    logger.info(f"Saved training time comparison to {save_path}")
    plt.close()


def create_confusion_matrices(models: dict, X_test: np.ndarray, y_test: np.ndarray, save_path: str):
    """Plot confusion matrices for all models."""
    from sklearn.metrics import confusion_matrix
    
    n_models = len(models)
    cols = 2
    rows = (n_models + 1) // 2
    
    fig, axes = plt.subplots(rows, cols, figsize=(12, 4*rows))
    axes = axes.flatten() if n_models > 1 else [axes]
    
    for idx, (model_name, model) in enumerate(models.items()):
        try:
            # Get predictions
            if hasattr(model, 'predict_anomaly'):
                y_pred = model.predict_anomaly(X_test)
            elif hasattr(model, 'predict'):
                y_pred = model.predict(X_test)
            else:
                continue
            
            # Calculate confusion matrix
            cm = confusion_matrix(y_test, y_pred)
            
            # Plot
            ax = axes[idx]
            im = ax.imshow(cm, cmap='Blues')
            
            # Set labels
            ax.set_xticks([0, 1])
            ax.set_yticks([0, 1])
            ax.set_xticklabels(['Normal', 'Anomaly'])
            ax.set_yticklabels(['Normal', 'Anomaly'])
            ax.set_xlabel('Predicted', fontsize=11)
            ax.set_ylabel('Actual', fontsize=11)
            ax.set_title(f'{model_name}', fontsize=12, fontweight='bold')
            
            # Add text annotations
            for i in range(2):
                for j in range(2):
                    text = ax.text(j, i, cm[i, j],
                                 ha="center", va="center", 
                                 color="white" if cm[i, j] > cm.max()/2 else "black",
                                 fontsize=14, fontweight='bold')
            
            # Colorbar
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            
        except Exception as e:
            logger.warning(f"Could not plot confusion matrix for {model_name}: {e}")
    
    # Hide unused subplots
    for idx in range(len(models), len(axes)):
        axes[idx].axis('off')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    logger.info(f"Saved confusion matrices to {save_path}")
    plt.close()


def main(args):
    """Main comparison pipeline."""
    logger.info("=" * 80)
    logger.info("MODEL COMPARISON")
    logger.info("=" * 80)
    
    # Load data
    logger.info("\nLoading test data...")
    data = load_processed_data('data/processed')
    X_test = data['X_test']
    y_test = data['y_test']
    logger.info(f"Test samples: {len(X_test)}")
    
    # Load models
    logger.info("\nLoading trained models...")
    models = load_models()
    logger.info(f"Loaded {len(models)} models: {list(models.keys())}")
    
    # Load metrics
    logger.info("\nLoading saved metrics...")
    metrics = load_metrics()
    
    # Create comparison table
    logger.info("\nCreating comparison table...")
    df_comparison = create_comparison_table(metrics)
    
    # Print table
    print("\n" + "=" * 100)
    print("MODEL PERFORMANCE COMPARISON")
    print("=" * 100)
    print(df_comparison.to_string(index=False))
    print("=" * 100)
    
    # Save table
    results_dir = Path('results')
    results_dir.mkdir(parents=True, exist_ok=True)
    
    df_comparison.to_csv(results_dir / 'model_comparison.csv', index=False)
    logger.info(f"\nSaved comparison table to {results_dir / 'model_comparison.csv'}")
    
    # Generate plots
    if args.plot:
        logger.info("\nGenerating comparison plots...")
        
        # Metrics comparison
        plot_metrics_comparison(df_comparison, results_dir / 'metrics_comparison.png')
        
        # ROC curves
        if models:
            plot_roc_curves(models, X_test, y_test, results_dir / 'roc_curves_comparison.png')
        
        # Training time
        plot_training_time_comparison(df_comparison, results_dir / 'training_time_comparison.png')
        
        # Confusion matrices
        if models:
            create_confusion_matrices(models, X_test, y_test, results_dir / 'confusion_matrices.png')
    
    # Identify best model
    best_model = df_comparison.iloc[0]
    logger.info("\n" + "=" * 80)
    logger.info("BEST MODEL (by F1-Score)")
    logger.info("=" * 80)
    logger.info(f"Model: {best_model['Model']}")
    logger.info(f"F1-Score: {best_model['F1-Score']:.4f}")
    logger.info(f"Accuracy: {best_model['Accuracy']:.4f}")
    logger.info(f"Precision: {best_model['Precision']:.4f}")
    logger.info(f"Recall: {best_model['Recall']:.4f}")
    logger.info(f"FPR: {best_model['FPR']:.4f}")
    
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Compare all anomaly detection models')
    parser.add_argument(
        '--plot',
        action='store_true',
        default=True,
        help='Generate comparison plots'
    )
    
    args = parser.parse_args()
    
    exit_code = main(args)
    sys.exit(exit_code)
