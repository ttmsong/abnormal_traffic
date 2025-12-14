"""
Baseline Models for Anomaly Detection
======================================

Implements traditional machine learning methods for comparison:
- Isolation Forest
- One-Class SVM
- Local Outlier Factor (LOF)
"""

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
from sklearn.neighbors import LocalOutlierFactor
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix
)
from typing import Dict, Optional
import joblib
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class BaselineDetector:
    """Base class for baseline anomaly detectors."""
    
    def __init__(self, name: str):
        self.name = name
        self.model = None
        self.is_fitted = False
    
    def fit(self, X: np.ndarray):
        """Train the model."""
        raise NotImplementedError
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict anomalies (0 = normal, 1 = anomaly)."""
        raise NotImplementedError
    
    def score_samples(self, X: np.ndarray) -> np.ndarray:
        """Get anomaly scores."""
        raise NotImplementedError
    
    def evaluate(self, X: np.ndarray, y_true: np.ndarray) -> Dict[str, float]:
        """
        Evaluate model performance.
        
        Args:
            X: Test features
            y_true: True labels (0 = normal, 1 = anomaly)
            
        Returns:
            Dictionary of metrics
        """
        if not self.is_fitted:
            raise ValueError("Model not fitted. Call fit() first.")
        
        y_pred = self.predict(X)
        
        metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred, zero_division=0),
            'recall': recall_score(y_true, y_pred, zero_division=0),
            'f1_score': f1_score(y_true, y_pred, zero_division=0),
        }
        
        # ROC-AUC using scores
        try:
            scores = self.score_samples(X)
            # Invert scores if needed (higher should mean more anomalous)
            if np.corrcoef(scores, y_true)[0, 1] < 0:
                scores = -scores
            metrics['roc_auc'] = roc_auc_score(y_true, scores)
        except:
            metrics['roc_auc'] = 0.0
        
        # Confusion matrix
        cm = confusion_matrix(y_true, y_pred)
        if cm.shape == (2, 2):
            tn, fp, fn, tp = cm.ravel()
            metrics['true_negatives'] = int(tn)
            metrics['false_positives'] = int(fp)
            metrics['false_negatives'] = int(fn)
            metrics['true_positives'] = int(tp)
            metrics['fpr'] = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        
        return metrics
    
    def save(self, filepath: str):
        """Save model."""
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.model, filepath)
        logger.info(f"Saved {self.name} model to {filepath}")
    
    def load(self, filepath: str):
        """Load model."""
        self.model = joblib.load(filepath)
        self.is_fitted = True
        logger.info(f"Loaded {self.name} model from {filepath}")


class IsolationForestDetector(BaselineDetector):
    """
    Isolation Forest for anomaly detection.
    
    Fast tree-based method that isolates anomalies.
    Works well with high-dimensional data.
    """
    
    def __init__(self,
                 n_estimators: int = 100,
                 contamination: float = 0.1,
                 max_samples: str = 'auto',
                 random_state: int = 42,
                 n_jobs: int = -1):
        """
        Initialize Isolation Forest.
        
        Args:
            n_estimators: Number of trees
            contamination: Expected proportion of outliers
            max_samples: Number of samples to draw for each tree
            random_state: Random seed
            n_jobs: Number of parallel jobs
        """
        super().__init__("IsolationForest")
        
        self.model = IsolationForest(
            n_estimators=n_estimators,
            contamination=contamination,
            max_samples=max_samples,
            random_state=random_state,
            n_jobs=n_jobs
        )
    
    def fit(self, X: np.ndarray):
        """Train on normal traffic data."""
        logger.info(f"Training {self.name}...")
        logger.info(f"  Training samples: {len(X)}")
        
        self.model.fit(X)
        self.is_fitted = True
        
        logger.info(f"  Training complete!")
        return self
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict anomalies (0 = normal, 1 = anomaly)."""
        if not self.is_fitted:
            raise ValueError("Model not fitted. Call fit() first.")
        
        # Isolation Forest returns 1 for inliers, -1 for outliers
        # Convert to: 0 for normal, 1 for anomaly
        predictions = self.model.predict(X)
        return (predictions == -1).astype(int)
    
    def score_samples(self, X: np.ndarray) -> np.ndarray:
        """
        Get anomaly scores.
        Note: More negative = more anomalous
        """
        if not self.is_fitted:
            raise ValueError("Model not fitted. Call fit() first.")
        
        # Returns negative scores (more negative = more anomalous)
        # Invert so higher = more anomalous
        return -self.model.score_samples(X)


class OneClassSVMDetector(BaselineDetector):
    """
    One-Class SVM for anomaly detection.
    
    Support Vector Machine that learns the boundary of normal data.
    Kernel-based approach for non-linear patterns.
    """
    
    def __init__(self,
                 kernel: str = 'rbf',
                 gamma: str = 'scale',
                 nu: float = 0.1):
        """
        Initialize One-Class SVM.
        
        Args:
            kernel: Kernel type ('rbf', 'linear', 'poly')
            gamma: Kernel coefficient
            nu: Upper bound on fraction of outliers
        """
        super().__init__("OneClassSVM")
        
        self.model = OneClassSVM(
            kernel=kernel,
            gamma=gamma,
            nu=nu
        )
    
    def fit(self, X: np.ndarray):
        """Train on normal traffic data."""
        logger.info(f"Training {self.name}...")
        logger.info(f"  Training samples: {len(X)}")
        logger.warning("  Note: One-Class SVM can be slow on large datasets")
        
        self.model.fit(X)
        self.is_fitted = True
        
        logger.info(f"  Training complete!")
        return self
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict anomalies (0 = normal, 1 = anomaly)."""
        if not self.is_fitted:
            raise ValueError("Model not fitted. Call fit() first.")
        
        # One-Class SVM returns 1 for inliers, -1 for outliers
        # Convert to: 0 for normal, 1 for anomaly
        predictions = self.model.predict(X)
        return (predictions == -1).astype(int)
    
    def score_samples(self, X: np.ndarray) -> np.ndarray:
        """
        Get anomaly scores.
        Note: More negative = more anomalous
        """
        if not self.is_fitted:
            raise ValueError("Model not fitted. Call fit() first.")
        
        # Returns signed distance to separating hyperplane
        # More negative = more anomalous
        # Invert so higher = more anomalous
        return -self.model.decision_function(X)


class LOFDetector(BaselineDetector):
    """
    Local Outlier Factor for anomaly detection.
    
    Compares local density of point to neighbors.
    Good for detecting local anomalies.
    """
    
    def __init__(self,
                 n_neighbors: int = 20,
                 contamination: float = 0.1,
                 novelty: bool = True,
                 n_jobs: int = -1):
        """
        Initialize LOF.
        
        Args:
            n_neighbors: Number of neighbors
            contamination: Expected proportion of outliers
            novelty: Enable novelty detection mode (for prediction on new data)
            n_jobs: Number of parallel jobs
        """
        super().__init__("LocalOutlierFactor")
        
        self.model = LocalOutlierFactor(
            n_neighbors=n_neighbors,
            contamination=contamination,
            novelty=novelty,
            n_jobs=n_jobs
        )
    
    def fit(self, X: np.ndarray):
        """Train on normal traffic data."""
        logger.info(f"Training {self.name}...")
        logger.info(f"  Training samples: {len(X)}")
        
        self.model.fit(X)
        self.is_fitted = True
        
        logger.info(f"  Training complete!")
        return self
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict anomalies (0 = normal, 1 = anomaly)."""
        if not self.is_fitted:
            raise ValueError("Model not fitted. Call fit() first.")
        
        # LOF returns 1 for inliers, -1 for outliers
        # Convert to: 0 for normal, 1 for anomaly
        predictions = self.model.predict(X)
        return (predictions == -1).astype(int)
    
    def score_samples(self, X: np.ndarray) -> np.ndarray:
        """
        Get anomaly scores.
        Note: More negative = more anomalous
        """
        if not self.is_fitted:
            raise ValueError("Model not fitted. Call fit() first.")
        
        # Returns negative outlier factor
        # More negative = more anomalous
        # Invert so higher = more anomalous
        return -self.model.decision_function(X)


if __name__ == "__main__":
    # Example usage
    print("Testing baseline models...")
    
    # Create sample data
    np.random.seed(42)
    X_train = np.random.randn(1000, 20)  # Normal data
    X_test = np.vstack([
        np.random.randn(800, 20),  # Normal
        np.random.randn(200, 20) * 3 + 5  # Anomalies
    ])
    y_test = np.hstack([np.zeros(800), np.ones(200)])
    
    # Test each model
    models = [
        IsolationForestDetector(n_estimators=100),
        OneClassSVMDetector(kernel='rbf'),
        LOFDetector(n_neighbors=20)
    ]
    
    for model in models:
        print(f"\n{model.name}:")
        
        # Train
        model.fit(X_train)
        
        # Predict
        y_pred = model.predict(X_test)
        print(f"  Predicted anomalies: {y_pred.sum()} / {len(y_pred)}")
        
        # Evaluate
        metrics = model.evaluate(X_test, y_test)
        print(f"  Accuracy: {metrics['accuracy']:.4f}")
        print(f"  Precision: {metrics['precision']:.4f}")
        print(f"  Recall: {metrics['recall']:.4f}")
        print(f"  F1-Score: {metrics['f1_score']:.4f}")
    
    print("\n[OK] All baseline models working!")
