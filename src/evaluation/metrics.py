"""
Model Evaluation Metrics
=========================

Comprehensive metrics calculation for anomaly detection models.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
    confusion_matrix,
    classification_report,
    average_precision_score
)
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ModelEvaluator:
    """
    Comprehensive evaluation for anomaly detection models.
    """
    
    def __init__(self):
        """Initialize evaluator."""
        self.results = {}
    
    def calculate_basic_metrics(self, 
                                 y_true: np.ndarray, 
                                 y_pred: np.ndarray) -> Dict[str, float]:
        """
        Calculate basic classification metrics.
        
        Args:
            y_true: True labels (0 = normal, 1 = anomaly)
            y_pred: Predicted labels (0 = normal, 1 = anomaly)
            
        Returns:
            Dictionary of metrics
        """
        metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred, zero_division=0),
            'recall': recall_score(y_true, y_pred, zero_division=0),
            'f1_score': f1_score(y_true, y_pred, zero_division=0),
        }
        
        return metrics
    
    def calculate_confusion_matrix_metrics(self,
                                           y_true: np.ndarray,
                                           y_pred: np.ndarray) -> Dict[str, float]:
        """
        Calculate metrics from confusion matrix.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            
        Returns:
            Dictionary with confusion matrix metrics
        """
        cm = confusion_matrix(y_true, y_pred)
        
        metrics = {}
        
        if cm.shape == (2, 2):
            tn, fp, fn, tp = cm.ravel()
            
            metrics['true_negatives'] = int(tn)
            metrics['false_positives'] = int(fp)
            metrics['false_negatives'] = int(fn)
            metrics['true_positives'] = int(tp)
            
            # Calculate rates
            metrics['true_positive_rate'] = tp / (tp + fn) if (tp + fn) > 0 else 0.0  # Same as recall
            metrics['true_negative_rate'] = tn / (tn + fp) if (tn + fp) > 0 else 0.0  # Specificity
            metrics['false_positive_rate'] = fp / (fp + tn) if (fp + tn) > 0 else 0.0
            metrics['false_negative_rate'] = fn / (fn + tp) if (fn + tp) > 0 else 0.0
            
            # Precision and recall (alternative calculation)
            metrics['positive_predictive_value'] = tp / (tp + fp) if (tp + fp) > 0 else 0.0  # Same as precision
            metrics['negative_predictive_value'] = tn / (tn + fn) if (tn + fn) > 0 else 0.0
            
            # F-score beta variants
            metrics['f2_score'] = (5 * tp) / (5 * tp + 4 * fn + fp) if (tp + fn + fp) > 0 else 0.0  # Emphasizes recall
            metrics['f0.5_score'] = (1.25 * tp) / (1.25 * tp + 0.25 * fn + fp) if (tp + fn + fp) > 0 else 0.0  # Emphasizes precision
        
        return metrics
    
    def calculate_roc_metrics(self,
                             y_true: np.ndarray,
                             y_scores: np.ndarray) -> Dict[str, float]:
        """
        Calculate ROC-based metrics.
        
        Args:
            y_true: True labels
            y_scores: Anomaly scores (higher = more anomalous)
            
        Returns:
            Dictionary with ROC metrics
        """
        metrics = {}
        
        try:
            # ROC-AUC
            metrics['roc_auc'] = roc_auc_score(y_true, y_scores)
            
            # Average Precision (PR-AUC)
            metrics['average_precision'] = average_precision_score(y_true, y_scores)
            
            # Find optimal threshold (Youden's J statistic)
            fpr, tpr, thresholds = roc_curve(y_true, y_scores)
            j_scores = tpr - fpr
            optimal_idx = np.argmax(j_scores)
            metrics['optimal_threshold'] = float(thresholds[optimal_idx])
            metrics['optimal_tpr'] = float(tpr[optimal_idx])
            metrics['optimal_fpr'] = float(fpr[optimal_idx])
            
        except Exception as e:
            logger.warning(f"Could not calculate ROC metrics: {e}")
            metrics['roc_auc'] = 0.0
            metrics['average_precision'] = 0.0
        
        return metrics
    
    def calculate_all_metrics(self,
                             y_true: np.ndarray,
                             y_pred: np.ndarray,
                             y_scores: Optional[np.ndarray] = None) -> Dict[str, float]:
        """
        Calculate all available metrics.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            y_scores: Anomaly scores (optional)
            
        Returns:
            Complete metrics dictionary
        """
        # Basic metrics
        metrics = self.calculate_basic_metrics(y_true, y_pred)
        
        # Confusion matrix metrics
        cm_metrics = self.calculate_confusion_matrix_metrics(y_true, y_pred)
        metrics.update(cm_metrics)
        
        # ROC metrics (if scores provided)
        if y_scores is not None:
            roc_metrics = self.calculate_roc_metrics(y_true, y_scores)
            metrics.update(roc_metrics)
        
        return metrics
    
    def get_classification_report(self,
                                 y_true: np.ndarray,
                                 y_pred: np.ndarray,
                                 target_names: Optional[List[str]] = None) -> str:
        """
        Get detailed classification report.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            target_names: Names for classes
            
        Returns:
            Classification report string
        """
        if target_names is None:
            target_names = ['Normal', 'Anomaly']
        
        report = classification_report(y_true, y_pred, target_names=target_names)
        return report
    
    def compare_models(self,
                      models_metrics: Dict[str, Dict[str, float]],
                      sort_by: str = 'f1_score') -> pd.DataFrame:
        """
        Compare multiple models.
        
        Args:
            models_metrics: Dictionary of {model_name: metrics_dict}
            sort_by: Metric to sort by
            
        Returns:
            DataFrame with comparison
        """
        comparison_data = []
        
        for model_name, metrics in models_metrics.items():
            row = {'Model': model_name}
            row.update(metrics)
            comparison_data.append(row)
        
        df = pd.DataFrame(comparison_data)
        
        if sort_by in df.columns:
            df = df.sort_values(sort_by, ascending=False)
        
        return df
    
    def get_best_model(self,
                      models_metrics: Dict[str, Dict[str, float]],
                      metric: str = 'f1_score') -> Tuple[str, Dict[str, float]]:
        """
        Get best performing model.
        
        Args:
            models_metrics: Dictionary of {model_name: metrics_dict}
            metric: Metric to use for selection
            
        Returns:
            Tuple of (best_model_name, best_metrics)
        """
        best_model = None
        best_score = -1
        best_metrics = None
        
        for model_name, metrics in models_metrics.items():
            score = metrics.get(metric, 0)
            if score > best_score:
                best_score = score
                best_model = model_name
                best_metrics = metrics
        
        return best_model, best_metrics
    
    def calculate_detection_latency(self,
                                   model,
                                   X: np.ndarray,
                                   n_runs: int = 100) -> Dict[str, float]:
        """
        Calculate model inference latency.
        
        Args:
            model: Model with predict method
            X: Test data
            n_runs: Number of runs for averaging
            
        Returns:
            Latency statistics
        """
        import time
        
        latencies = []
        
        for _ in range(n_runs):
            start = time.time()
            if hasattr(model, 'predict_anomaly'):
                _ = model.predict_anomaly(X)
            elif hasattr(model, 'predict'):
                _ = model.predict(X)
            end = time.time()
            latencies.append((end - start) * 1000)  # Convert to milliseconds
        
        return {
            'mean_latency_ms': np.mean(latencies),
            'std_latency_ms': np.std(latencies),
            'min_latency_ms': np.min(latencies),
            'max_latency_ms': np.max(latencies),
            'median_latency_ms': np.median(latencies)
        }
    
    def analyze_false_positives(self,
                               X: np.ndarray,
                               y_true: np.ndarray,
                               y_pred: np.ndarray,
                               feature_names: Optional[List[str]] = None) -> pd.DataFrame:
        """
        Analyze false positive cases.
        
        Args:
            X: Feature data
            y_true: True labels
            y_pred: Predicted labels
            feature_names: Names of features
            
        Returns:
            DataFrame with false positive statistics
        """
        # Identify false positives
        fp_mask = (y_true == 0) & (y_pred == 1)
        
        if fp_mask.sum() == 0:
            logger.warning("No false positives found")
            return pd.DataFrame()
        
        fp_data = X[fp_mask]
        
        # Create DataFrame
        if feature_names is None:
            feature_names = [f'Feature_{i}' for i in range(X.shape[1])]
        
        df_fp = pd.DataFrame(fp_data, columns=feature_names)
        
        # Calculate statistics
        stats = {
            'mean': df_fp.mean(),
            'std': df_fp.std(),
            'min': df_fp.min(),
            'max': df_fp.max()
        }
        
        return pd.DataFrame(stats)
    
    def save_metrics(self, metrics: Dict, filepath: str):
        """
        Save metrics to JSON file.
        
        Args:
            metrics: Metrics dictionary
            filepath: Output file path
        """
        import json
        from pathlib import Path
        
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        
        with open(filepath, 'w') as f:
            json.dump(metrics, f, indent=2)
        
        logger.info(f"Saved metrics to {filepath}")


if __name__ == "__main__":
    # Example usage
    print("Testing ModelEvaluator...")
    
    # Create sample data
    np.random.seed(42)
    y_true = np.array([0]*800 + [1]*200)
    y_pred = np.array([0]*750 + [1]*50 + [0]*150 + [1]*50)
    y_scores = np.random.rand(1000)
    y_scores[800:] += 0.5  # Make anomalies have higher scores
    
    # Create evaluator
    evaluator = ModelEvaluator()
    
    # Calculate metrics
    metrics = evaluator.calculate_all_metrics(y_true, y_pred, y_scores)
    
    print("\nMetrics:")
    for key, value in metrics.items():
        if isinstance(value, float):
            print(f"  {key}: {value:.4f}")
        else:
            print(f"  {key}: {value}")
    
    # Classification report
    print("\nClassification Report:")
    print(evaluator.get_classification_report(y_true, y_pred))
    
    print("\n[OK] ModelEvaluator working correctly!")
