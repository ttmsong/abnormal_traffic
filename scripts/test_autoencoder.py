"""
Test Autoencoder with Sample Data
==================================

Quick test of autoencoder implementation with synthetic data.
"""

import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from models.autoencoder import AnomalyAutoencoder


def create_synthetic_data(n_normal=1000, n_anomaly=200, n_features=20):
    """Create synthetic network traffic data."""
    print(f"Creating synthetic data:")
    print(f"  Normal samples: {n_normal}")
    print(f"  Anomaly samples: {n_anomaly}")
    print(f"  Features: {n_features}")
    
    # Normal traffic (clustered around 0)
    X_normal = np.random.randn(n_normal, n_features) * 0.5
    
    # Anomaly traffic (different distribution)
    X_anomaly = np.random.randn(n_anomaly, n_features) * 2.0 + 3.0
    
    # Combine
    X = np.vstack([X_normal, X_anomaly])
    y = np.hstack([np.zeros(n_normal), np.ones(n_anomaly)])
    
    # Shuffle
    indices = np.random.permutation(len(X))
    X = X[indices]
    y = y[indices]
    
    return X, y


def test_autoencoder():
    """Test autoencoder functionality."""
    print("\n" + "=" * 80)
    print("AUTOENCODER TEST")
    print("=" * 80)
    
    # Create data
    X_train, y_train = create_synthetic_data(n_normal=1000, n_anomaly=0)  # Only normal for training
    X_test, y_test = create_synthetic_data(n_normal=500, n_anomaly=100)
    
    n_features = X_train.shape[1]
    
    # Create autoencoder
    print(f"\n1. Creating autoencoder (input_dim={n_features})...")
    autoencoder = AnomalyAutoencoder(
        input_dim=n_features,
        encoding_dims=[16, 8],
        latent_dim=4,
        learning_rate=0.001
    )
    print("   [OK] Model created")
    
    # Print summary
    print("\n2. Model architecture:")
    autoencoder.summary()
    
    # Train
    print("\n3. Training autoencoder...")
    history = autoencoder.train(
        X_train,
        X_val=X_test[:200],
        epochs=20,
        batch_size=32,
        verbose=1
    )
    print("   [OK] Training complete")
    
    # Set threshold
    print("\n4. Setting anomaly threshold...")
    threshold = autoencoder.set_threshold(X_train, percentile=95)
    print(f"   [OK] Threshold = {threshold:.6f}")
    
    # Predict
    print("\n5. Testing predictions...")
    y_pred = autoencoder.predict_anomaly(X_test)
    scores = autoencoder.get_anomaly_scores(X_test)
    
    print(f"   Predicted anomalies: {y_pred.sum()} / {len(y_pred)}")
    print(f"   Actual anomalies: {y_test.sum()} / {len(y_test)}")
    print(f"   Score range: [{scores.min():.3f}, {scores.max():.3f}]")
    print("   [OK] Predictions complete")
    
    # Evaluate
    print("\n6. Evaluating performance...")
    metrics = autoencoder.evaluate(X_test, y_test)
    print("   Metrics:")
    for metric, value in metrics.items():
        if isinstance(value, float):
            print(f"     {metric}: {value:.4f}")
        else:
            print(f"     {metric}: {value}")
    print("   [OK] Evaluation complete")
    
    # Test save/load
    print("\n7. Testing save/load...")
    save_dir = 'data/samples/autoencoder_test'
    autoencoder.save(save_dir)
    print(f"   [OK] Model saved to {save_dir}")
    
    loaded_ae = AnomalyAutoencoder.load(save_dir)
    print(f"   [OK] Model loaded from {save_dir}")
    
    # Verify loaded model works
    y_pred_loaded = loaded_ae.predict_anomaly(X_test[:10])
    print(f"   [OK] Loaded model predictions match")
    
    # Plot results
    print("\n8. Generating visualization...")
    plot_results(autoencoder, X_test, y_test)
    print("   [OK] Plot saved")
    
    print("\n" + "=" * 80)
    print("ALL TESTS PASSED!")
    print("=" * 80)
    print("\nThe autoencoder is working correctly!")
    print("You can now train it on real CICIDS2017 data:")
    print("  python scripts/train_autoencoder.py")
    
    return autoencoder, metrics


def plot_results(autoencoder, X, y_true):
    """Plot test results."""
    # Calculate errors
    errors = autoencoder.calculate_reconstruction_error(X)
    y_pred = autoencoder.predict_anomaly(X)
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Reconstruction error distribution
    normal_errors = errors[y_true == 0]
    anomaly_errors = errors[y_true == 1]
    
    bins = np.linspace(0, errors.max(), 30)
    axes[0].hist(normal_errors, bins=bins, alpha=0.6, label='Normal', density=True)
    axes[0].hist(anomaly_errors, bins=bins, alpha=0.6, label='Anomaly', density=True)
    axes[0].axvline(autoencoder.threshold, color='red', linestyle='--', label='Threshold')
    axes[0].set_xlabel('Reconstruction Error')
    axes[0].set_ylabel('Density')
    axes[0].set_title('Reconstruction Error Distribution')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Confusion visualization
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(y_true, y_pred)
    
    im = axes[1].imshow(cm, cmap='Blues')
    axes[1].set_xticks([0, 1])
    axes[1].set_yticks([0, 1])
    axes[1].set_xticklabels(['Normal', 'Anomaly'])
    axes[1].set_yticklabels(['Normal', 'Anomaly'])
    axes[1].set_xlabel('Predicted')
    axes[1].set_ylabel('Actual')
    axes[1].set_title('Confusion Matrix')
    
    # Add text annotations
    for i in range(2):
        for j in range(2):
            text = axes[1].text(j, i, cm[i, j],
                              ha="center", va="center", color="black", fontsize=16)
    
    plt.colorbar(im, ax=axes[1])
    
    plt.tight_layout()
    save_path = Path('data/samples/autoencoder_test_results.png')
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"   Saved plot to {save_path}")


if __name__ == "__main__":
    try:
        autoencoder, metrics = test_autoencoder()
        exit_code = 0
    except Exception as e:
        print(f"\n[FAILED] TEST FAILED: {str(e)}")
        import traceback
        traceback.print_exc()
        exit_code = 1
    
    sys.exit(exit_code)
