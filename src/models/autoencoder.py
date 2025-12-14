"""
Autoencoder Model for Anomaly Detection
========================================

Deep learning autoencoder implementation for detecting
network traffic anomalies using reconstruction error.
"""

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models, callbacks
from tensorflow.keras.optimizers import Adam
from typing import List, Tuple, Optional, Dict, Any
from pathlib import Path
import joblib
import json
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class AnomalyAutoencoder:
    """
    Autoencoder for anomaly detection in network traffic.
    
    The model learns to reconstruct normal traffic patterns.
    Anomalies are detected by high reconstruction error.
    """
    
    def __init__(self, 
                 input_dim: int,
                 encoding_dims: List[int] = [64, 32, 16, 8],
                 latent_dim: int = 4,
                 activation: str = 'relu',
                 output_activation: str = 'sigmoid',
                 learning_rate: float = 0.001,
                 name: str = 'autoencoder'):
        """
        Initialize Autoencoder.
        
        Args:
            input_dim: Number of input features
            encoding_dims: List of hidden layer dimensions for encoder
            latent_dim: Dimension of latent space (bottleneck)
            activation: Activation function for hidden layers
            output_activation: Activation function for output layer
            learning_rate: Learning rate for optimizer
            name: Model name
        """
        self.input_dim = input_dim
        self.encoding_dims = encoding_dims
        self.latent_dim = latent_dim
        self.activation = activation
        self.output_activation = output_activation
        self.learning_rate = learning_rate
        self.name = name
        
        self.model = None
        self.encoder = None
        self.decoder = None
        self.history = None
        self.threshold = None
        
        # Build model
        self._build_model()
    
    def _build_model(self):
        """Build the autoencoder architecture."""
        
        # Input layer
        input_layer = layers.Input(shape=(self.input_dim,), name='input')
        
        # Encoder
        x = input_layer
        for i, dim in enumerate(self.encoding_dims):
            x = layers.Dense(
                dim, 
                activation=self.activation,
                name=f'encoder_{i+1}'
            )(x)
            x = layers.BatchNormalization(name=f'bn_encoder_{i+1}')(x)
            x = layers.Dropout(0.2, name=f'dropout_encoder_{i+1}')(x)
        
        # Latent space (bottleneck)
        latent = layers.Dense(
            self.latent_dim,
            activation=self.activation,
            name='latent'
        )(x)
        
        # Decoder (mirror of encoder)
        x = latent
        for i, dim in enumerate(reversed(self.encoding_dims)):
            x = layers.Dense(
                dim,
                activation=self.activation,
                name=f'decoder_{i+1}'
            )(x)
            x = layers.BatchNormalization(name=f'bn_decoder_{i+1}')(x)
            x = layers.Dropout(0.2, name=f'dropout_decoder_{i+1}')(x)
        
        # Output layer (reconstruction)
        output_layer = layers.Dense(
            self.input_dim,
            activation=self.output_activation,
            name='output'
        )(x)
        
        # Create full autoencoder model
        self.model = models.Model(
            inputs=input_layer,
            outputs=output_layer,
            name=self.name
        )
        
        # Create encoder model (for getting latent representations)
        self.encoder = models.Model(
            inputs=input_layer,
            outputs=latent,
            name=f'{self.name}_encoder'
        )
        
        # Compile model
        self.model.compile(
            optimizer=Adam(learning_rate=self.learning_rate),
            loss='mse',  # Mean Squared Error for reconstruction
            metrics=['mae']  # Mean Absolute Error
        )
        
        logger.info(f"Built autoencoder model:")
        logger.info(f"  Input dimension: {self.input_dim}")
        logger.info(f"  Encoding path: {self.encoding_dims}")
        logger.info(f"  Latent dimension: {self.latent_dim}")
        logger.info(f"  Total parameters: {self.model.count_params():,}")
    
    def summary(self):
        """Print model summary."""
        return self.model.summary()
    
    def train(self,
              X_train: np.ndarray,
              X_val: Optional[np.ndarray] = None,
              epochs: int = 100,
              batch_size: int = 256,
              early_stopping: bool = True,
              patience: int = 10,
              min_delta: float = 0.0001,
              verbose: int = 1) -> keras.callbacks.History:
        """
        Train the autoencoder on normal traffic data.
        
        Args:
            X_train: Training data (normal traffic only)
            X_val: Validation data (optional)
            epochs: Number of training epochs
            batch_size: Batch size
            early_stopping: Use early stopping
            patience: Early stopping patience
            min_delta: Minimum change for early stopping
            verbose: Verbosity level
            
        Returns:
            Training history
        """
        logger.info(f"\nTraining autoencoder...")
        logger.info(f"  Training samples: {len(X_train)}")
        if X_val is not None:
            logger.info(f"  Validation samples: {len(X_val)}")
        logger.info(f"  Epochs: {epochs}")
        logger.info(f"  Batch size: {batch_size}")
        
        # Callbacks
        callback_list = []
        
        if early_stopping:
            es = callbacks.EarlyStopping(
                monitor='val_loss' if X_val is not None else 'loss',
                patience=patience,
                min_delta=min_delta,
                restore_best_weights=True,
                verbose=1
            )
            callback_list.append(es)
        
        # Learning rate reduction
        lr_reducer = callbacks.ReduceLROnPlateau(
            monitor='val_loss' if X_val is not None else 'loss',
            factor=0.5,
            patience=5,
            min_lr=1e-7,
            verbose=1
        )
        callback_list.append(lr_reducer)
        
        # Train model (autoencoder reconstructs its input)
        self.history = self.model.fit(
            X_train, X_train,  # Input = Output for autoencoder
            validation_data=(X_val, X_val) if X_val is not None else None,
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callback_list,
            verbose=verbose
        )
        
        logger.info(f"\nTraining complete!")
        logger.info(f"  Final loss: {self.history.history['loss'][-1]:.6f}")
        if X_val is not None:
            logger.info(f"  Final val_loss: {self.history.history['val_loss'][-1]:.6f}")
        
        return self.history
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Reconstruct input data.
        
        Args:
            X: Input data
            
        Returns:
            Reconstructed data
        """
        return self.model.predict(X, verbose=0)
    
    def encode(self, X: np.ndarray) -> np.ndarray:
        """
        Get latent representations.
        
        Args:
            X: Input data
            
        Returns:
            Latent representations
        """
        return self.encoder.predict(X, verbose=0)
    
    def calculate_reconstruction_error(self, X: np.ndarray) -> np.ndarray:
        """
        Calculate reconstruction error for each sample.
        
        Args:
            X: Input data
            
        Returns:
            Array of reconstruction errors (MSE per sample)
        """
        X_reconstructed = self.predict(X)
        errors = np.mean(np.square(X - X_reconstructed), axis=1)
        return errors
    
    def set_threshold(self, X_normal: np.ndarray, percentile: float = 95.0):
        """
        Set anomaly threshold based on reconstruction errors of normal data.
        
        Args:
            X_normal: Normal traffic data
            percentile: Percentile to use as threshold (default: 95th)
        """
        errors = self.calculate_reconstruction_error(X_normal)
        self.threshold = np.percentile(errors, percentile)
        
        logger.info(f"\nAnomaly threshold set:")
        logger.info(f"  Percentile: {percentile}%")
        logger.info(f"  Threshold value: {self.threshold:.6f}")
        logger.info(f"  Min error: {errors.min():.6f}")
        logger.info(f"  Max error: {errors.max():.6f}")
        logger.info(f"  Mean error: {errors.mean():.6f}")
        
        return self.threshold
    
    def predict_anomaly(self, X: np.ndarray, threshold: Optional[float] = None) -> np.ndarray:
        """
        Predict anomalies based on reconstruction error.
        
        Args:
            X: Input data
            threshold: Custom threshold (uses self.threshold if None)
            
        Returns:
            Binary predictions (0 = normal, 1 = anomaly)
        """
        if threshold is None:
            if self.threshold is None:
                raise ValueError("Threshold not set. Call set_threshold() first.")
            threshold = self.threshold
        
        errors = self.calculate_reconstruction_error(X)
        predictions = (errors > threshold).astype(int)
        
        return predictions
    
    def get_anomaly_scores(self, X: np.ndarray) -> np.ndarray:
        """
        Get anomaly scores (normalized reconstruction errors).
        
        Args:
            X: Input data
            
        Returns:
            Anomaly scores in range [0, 1]
        """
        errors = self.calculate_reconstruction_error(X)
        
        # Normalize to [0, 1] using threshold
        if self.threshold is not None:
            scores = np.minimum(errors / self.threshold, 1.0)
        else:
            # Normalize using max error
            scores = errors / (errors.max() + 1e-10)
        
        return scores
    
    def evaluate(self, X: np.ndarray, y_true: np.ndarray) -> Dict[str, float]:
        """
        Evaluate model performance on labeled data.
        
        Args:
            X: Input features
            y_true: True labels (0 = normal, 1 = anomaly)
            
        Returns:
            Dictionary with evaluation metrics
        """
        from sklearn.metrics import (
            accuracy_score, precision_score, recall_score, 
            f1_score, roc_auc_score, confusion_matrix
        )
        
        # Get predictions
        y_pred = self.predict_anomaly(X)
        
        # Calculate metrics
        metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred, zero_division=0),
            'recall': recall_score(y_true, y_pred, zero_division=0),
            'f1_score': f1_score(y_true, y_pred, zero_division=0),
        }
        
        # ROC-AUC using anomaly scores
        scores = self.get_anomaly_scores(X)
        try:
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
    
    def save(self, save_dir: str):
        """
        Save model and configuration.
        
        Args:
            save_dir: Directory to save model
        """
        save_path = Path(save_dir)
        save_path.mkdir(parents=True, exist_ok=True)
        
        # Save Keras model
        self.model.save(save_path / 'model.keras')
        logger.info(f"Saved model to {save_path / 'model.keras'}")
        
        # Save encoder
        self.encoder.save(save_path / 'encoder.keras')
        logger.info(f"Saved encoder to {save_path / 'encoder.keras'}")
        
        # Save configuration
        config = {
            'input_dim': self.input_dim,
            'encoding_dims': self.encoding_dims,
            'latent_dim': self.latent_dim,
            'activation': self.activation,
            'output_activation': self.output_activation,
            'learning_rate': self.learning_rate,
            'name': self.name,
            'threshold': float(self.threshold) if self.threshold is not None else None
        }
        
        with open(save_path / 'config.json', 'w') as f:
            json.dump(config, f, indent=2)
        logger.info(f"Saved config to {save_path / 'config.json'}")
        
        # Save training history if available
        if self.history is not None:
            history_dict = {k: [float(v) for v in vals] 
                          for k, vals in self.history.history.items()}
            with open(save_path / 'history.json', 'w') as f:
                json.dump(history_dict, f, indent=2)
            logger.info(f"Saved history to {save_path / 'history.json'}")
    
    @classmethod
    def load(cls, load_dir: str) -> 'AnomalyAutoencoder':
        """
        Load saved model.
        
        Args:
            load_dir: Directory containing saved model
            
        Returns:
            Loaded AnomalyAutoencoder instance
        """
        load_path = Path(load_dir)
        
        # Load configuration
        with open(load_path / 'config.json', 'r') as f:
            config = json.load(f)
        
        # Create instance
        instance = cls(
            input_dim=config['input_dim'],
            encoding_dims=config['encoding_dims'],
            latent_dim=config['latent_dim'],
            activation=config['activation'],
            output_activation=config['output_activation'],
            learning_rate=config['learning_rate'],
            name=config['name']
        )
        
        # Load weights
        instance.model = keras.models.load_model(load_path / 'model.keras')
        instance.encoder = keras.models.load_model(load_path / 'encoder.keras')
        instance.threshold = config.get('threshold')
        
        logger.info(f"Loaded model from {load_dir}")
        
        return instance


if __name__ == "__main__":
    # Example usage
    print("Creating example autoencoder...")
    
    # Create sample data
    X_train = np.random.randn(1000, 50)  # 1000 samples, 50 features
    X_val = np.random.randn(200, 50)
    
    # Create autoencoder
    autoencoder = AnomalyAutoencoder(
        input_dim=50,
        encoding_dims=[32, 16, 8],
        latent_dim=4
    )
    
    # Print summary
    autoencoder.summary()
    
    # Train
    history = autoencoder.train(X_train, X_val, epochs=10, batch_size=32)
    
    # Set threshold
    autoencoder.set_threshold(X_train, percentile=95)
    
    # Predict
    X_test = np.random.randn(100, 50)
    predictions = autoencoder.predict_anomaly(X_test)
    scores = autoencoder.get_anomaly_scores(X_test)
    
    print(f"\nPredictions: {predictions.sum()} anomalies out of {len(predictions)}")
    print(f"Score range: [{scores.min():.3f}, {scores.max():.3f}]")
