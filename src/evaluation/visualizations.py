"""
Visualization Tools
===================

Comprehensive visualization utilities for anomaly detection analysis.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Optional, Tuple
from sklearn.metrics import (
    confusion_matrix,
    roc_curve,
    auc,
    precision_recall_curve
)
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.dpi'] = 100


class ResultVisualizer:
    """
    Visualization tools for anomaly detection results.
    """
    
    def __init__(self, style: str = 'whitegrid', figsize: Tuple[int, int] = (10, 6)):
        """
        Initialize visualizer.
        
        Args:
            style: Seaborn style
            figsize: Default figure size
        """
        sns.set_style(style)
        self.default_figsize = figsize
    
    def plot_confusion_matrix(self,
                             y_true: np.ndarray,
                             y_pred: np.ndarray,
                             labels: List[str] = None,
                             title: str = 'Confusion Matrix',
                             save_path: Optional[str] = None,
                             show: bool = True):
        """
        Plot confusion matrix.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            labels: Class labels
            title: Plot title
            save_path: Path to save plot
            show: Whether to display plot
        """
        if labels is None:
            labels = ['Normal', 'Anomaly']
        
        cm = confusion_matrix(y_true, y_pred)
        
        plt.figure(figsize=self.default_figsize)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=labels, yticklabels=labels,
                   cbar_kws={'label': 'Count'})
        
        plt.title(title, fontsize=14, fontweight='bold')
        plt.ylabel('Actual', fontsize=12)
        plt.xlabel('Predicted', fontsize=12)
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            logger.info(f"Saved confusion matrix to {save_path}")
        
        if show:
            plt.show()
        else:
            plt.close()
    
    def plot_roc_curve(self,
                      y_true: np.ndarray,
                      y_scores: np.ndarray,
                      label: str = 'Model',
                      title: str = 'ROC Curve',
                      save_path: Optional[str] = None,
                      show: bool = True):
        """
        Plot ROC curve.
        
        Args:
            y_true: True labels
            y_scores: Anomaly scores
            label: Model label
            title: Plot title
            save_path: Path to save plot
            show: Whether to display plot
        """
        fpr, tpr, _ = roc_curve(y_true, y_scores)
        roc_auc = auc(fpr, tpr)
        
        plt.figure(figsize=self.default_figsize)
        plt.plot(fpr, tpr, color='darkorange', lw=2,
                label=f'{label} (AUC = {roc_auc:.3f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', 
                label='Random (AUC = 0.500)')
        
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate', fontsize=12)
        plt.ylabel('True Positive Rate', fontsize=12)
        plt.title(title, fontsize=14, fontweight='bold')
        plt.legend(loc="lower right", fontsize=10)
        plt.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            logger.info(f"Saved ROC curve to {save_path}")
        
        if show:
            plt.show()
        else:
            plt.close()
    
    def plot_multiple_roc_curves(self,
                                models_data: Dict[str, Tuple[np.ndarray, np.ndarray]],
                                title: str = 'ROC Curves Comparison',
                                save_path: Optional[str] = None,
                                show: bool = True):
        """
        Plot multiple ROC curves for comparison.
        
        Args:
            models_data: Dict of {model_name: (y_true, y_scores)}
            title: Plot title
            save_path: Path to save plot
            show: Whether to display plot
        """
        plt.figure(figsize=self.default_figsize)
        
        colors = plt.cm.tab10(np.linspace(0, 1, len(models_data)))
        
        for (model_name, (y_true, y_scores)), color in zip(models_data.items(), colors):
            fpr, tpr, _ = roc_curve(y_true, y_scores)
            roc_auc = auc(fpr, tpr)
            plt.plot(fpr, tpr, color=color, lw=2,
                    label=f'{model_name} (AUC = {roc_auc:.3f})')
        
        plt.plot([0, 1], [0, 1], color='k', lw=2, linestyle='--',
                label='Random (AUC = 0.500)')
        
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate', fontsize=12)
        plt.ylabel('True Positive Rate', fontsize=12)
        plt.title(title, fontsize=14, fontweight='bold')
        plt.legend(loc="lower right", fontsize=10)
        plt.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            logger.info(f"Saved ROC curves to {save_path}")
        
        if show:
            plt.show()
        else:
            plt.close()
    
    def plot_precision_recall_curve(self,
                                    y_true: np.ndarray,
                                    y_scores: np.ndarray,
                                    label: str = 'Model',
                                    title: str = 'Precision-Recall Curve',
                                    save_path: Optional[str] = None,
                                    show: bool = True):
        """
        Plot precision-recall curve.
        
        Args:
            y_true: True labels
            y_scores: Anomaly scores
            label: Model label
            title: Plot title
            save_path: Path to save plot
            show: Whether to display plot
        """
        from sklearn.metrics import average_precision_score
        
        precision, recall, _ = precision_recall_curve(y_true, y_scores)
        avg_precision = average_precision_score(y_true, y_scores)
        
        plt.figure(figsize=self.default_figsize)
        plt.plot(recall, precision, color='b', lw=2,
                label=f'{label} (AP = {avg_precision:.3f})')
        
        plt.xlabel('Recall', fontsize=12)
        plt.ylabel('Precision', fontsize=12)
        plt.title(title, fontsize=14, fontweight='bold')
        plt.legend(loc="lower left", fontsize=10)
        plt.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            logger.info(f"Saved PR curve to {save_path}")
        
        if show:
            plt.show()
        else:
            plt.close()
    
    def plot_anomaly_score_distribution(self,
                                       scores_normal: np.ndarray,
                                       scores_anomaly: np.ndarray,
                                       threshold: Optional[float] = None,
                                       title: str = 'Anomaly Score Distribution',
                                       save_path: Optional[str] = None,
                                       show: bool = True):
        """
        Plot distribution of anomaly scores.
        
        Args:
            scores_normal: Scores for normal samples
            scores_anomaly: Scores for anomalous samples
            threshold: Decision threshold
            title: Plot title
            save_path: Path to save plot
            show: Whether to display plot
        """
        plt.figure(figsize=self.default_figsize)
        
        bins = np.linspace(
            min(scores_normal.min(), scores_anomaly.min()),
            max(scores_normal.max(), scores_anomaly.max()),
            50
        )
        
        plt.hist(scores_normal, bins=bins, alpha=0.6, 
                label='Normal', density=True, color='blue')
        plt.hist(scores_anomaly, bins=bins, alpha=0.6,
                label='Anomaly', density=True, color='red')
        
        if threshold is not None:
            plt.axvline(threshold, color='green', linestyle='--', lw=2,
                       label=f'Threshold = {threshold:.3f}')
        
        plt.xlabel('Anomaly Score', fontsize=12)
        plt.ylabel('Density', fontsize=12)
        plt.title(title, fontsize=14, fontweight='bold')
        plt.legend(fontsize=10)
        plt.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            logger.info(f"Saved score distribution to {save_path}")
        
        if show:
            plt.show()
        else:
            plt.close()
    
    def plot_metrics_comparison(self,
                              df_metrics: pd.DataFrame,
                              metrics: List[str] = None,
                              title: str = 'Model Performance Comparison',
                              save_path: Optional[str] = None,
                              show: bool = True):
        """
        Plot comparison of multiple metrics across models.
        
        Args:
            df_metrics: DataFrame with metrics (models as rows)
            metrics: List of metrics to plot
            title: Plot title
            save_path: Path to save plot
            show: Whether to display plot
        """
        if metrics is None:
            metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
        
        # Filter to available metrics
        available_metrics = [m for m in metrics if m in df_metrics.columns]
        
        n_metrics = len(available_metrics)
        n_cols = 2
        n_rows = (n_metrics + 1) // 2
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(14, 4*n_rows))
        axes = axes.flatten() if n_metrics > 1 else [axes]
        
        fig.suptitle(title, fontsize=16, fontweight='bold')
        
        for idx, metric in enumerate(available_metrics):
            ax = axes[idx]
            
            bars = ax.bar(df_metrics['Model'], df_metrics[metric], alpha=0.7)
            
            # Color bars
            colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(bars)))
            for bar, color in zip(bars, colors):
                bar.set_color(color)
            
            ax.set_ylabel(metric, fontsize=12)
            ax.set_title(metric, fontsize=12, fontweight='bold')
            ax.set_ylim(0, 1.0)
            ax.grid(True, alpha=0.3, axis='y')
            ax.set_xticklabels(df_metrics['Model'], rotation=45, ha='right')
            
            # Add value labels
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{height:.3f}',
                       ha='center', va='bottom', fontsize=9)
        
        # Hide unused subplots
        for idx in range(len(available_metrics), len(axes)):
            axes[idx].axis('off')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            logger.info(f"Saved metrics comparison to {save_path}")
        
        if show:
            plt.show()
        else:
            plt.close()
    
    def plot_feature_importance(self,
                               importance: np.ndarray,
                               feature_names: List[str],
                               top_n: int = 20,
                               title: str = 'Feature Importance',
                               save_path: Optional[str] = None,
                               show: bool = True):
        """
        Plot feature importance.
        
        Args:
            importance: Feature importance values
            feature_names: Names of features
            top_n: Number of top features to show
            title: Plot title
            save_path: Path to save plot
            show: Whether to display plot
        """
        # Sort by importance
        indices = np.argsort(importance)[::-1][:top_n]
        
        plt.figure(figsize=(10, max(6, top_n * 0.3)))
        
        plt.barh(range(top_n), importance[indices], align='center', alpha=0.7)
        plt.yticks(range(top_n), [feature_names[i] for i in indices])
        plt.xlabel('Importance', fontsize=12)
        plt.title(title, fontsize=14, fontweight='bold')
        plt.gca().invert_yaxis()
        plt.grid(True, alpha=0.3, axis='x')
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            logger.info(f"Saved feature importance to {save_path}")
        
        if show:
            plt.show()
        else:
            plt.close()
    
    def plot_training_history(self,
                             history: Dict[str, List[float]],
                             metrics: List[str] = None,
                             title: str = 'Training History',
                             save_path: Optional[str] = None,
                             show: bool = True):
        """
        Plot training history.
        
        Args:
            history: Training history dict
            metrics: Metrics to plot
            title: Plot title
            save_path: Path to save plot
            show: Whether to display plot
        """
        if metrics is None:
            metrics = ['loss', 'accuracy']
        
        # Filter available metrics
        available_metrics = [m for m in metrics if m in history or f'val_{m}' in history]
        
        n_metrics = len(available_metrics)
        
        fig, axes = plt.subplots(1, n_metrics, figsize=(6*n_metrics, 5))
        if n_metrics == 1:
            axes = [axes]
        
        fig.suptitle(title, fontsize=16, fontweight='bold')
        
        for idx, metric in enumerate(available_metrics):
            ax = axes[idx]
            
            if metric in history:
                ax.plot(history[metric], label=f'Train {metric}', lw=2)
            
            val_metric = f'val_{metric}'
            if val_metric in history:
                ax.plot(history[val_metric], label=f'Val {metric}', lw=2)
            
            ax.set_xlabel('Epoch', fontsize=12)
            ax.set_ylabel(metric.capitalize(), fontsize=12)
            ax.set_title(f'{metric.capitalize()} over Epochs', fontsize=12, fontweight='bold')
            ax.legend(fontsize=10)
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            logger.info(f"Saved training history to {save_path}")
        
        if show:
            plt.show()
        else:
            plt.close()


if __name__ == "__main__":
    # Example usage
    print("Testing ResultVisualizer...")
    
    # Create sample data
    np.random.seed(42)
    y_true = np.array([0]*800 + [1]*200)
    y_pred = np.array([0]*750 + [1]*50 + [0]*150 + [1]*50)
    y_scores = np.random.rand(1000)
    y_scores[800:] += 0.5
    
    # Create visualizer
    visualizer = ResultVisualizer()
    
    # Test confusion matrix
    print("\n1. Testing confusion matrix...")
    visualizer.plot_confusion_matrix(y_true, y_pred, show=False)
    print("   [OK]")
    
    # Test ROC curve
    print("2. Testing ROC curve...")
    visualizer.plot_roc_curve(y_true, y_scores, show=False)
    print("   [OK]")
    
    # Test score distribution
    print("3. Testing score distribution...")
    visualizer.plot_anomaly_score_distribution(
        y_scores[y_true == 0],
        y_scores[y_true == 1],
        threshold=0.6,
        show=False
    )
    print("   [OK]")
    
    print("\n[OK] ResultVisualizer working correctly!")
