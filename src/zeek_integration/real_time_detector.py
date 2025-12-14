"""
Real-Time Anomaly Detector
===========================

Real-time anomaly detection using Zeek logs and trained models.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import time
import json
from typing import Dict, List, Optional, Tuple
from datetime import datetime
import logging

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.zeek_integration.log_parser import ZeekLogParser
from src.models.autoencoder import AnomalyAutoencoder
from src.models.baselines import IsolationForestDetector, OneClassSVMDetector, LOFDetector
import joblib

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class RealTimeDetector:
    """
    Real-time anomaly detection from Zeek logs.
    """
    
    def __init__(self,
                 model_path: str,
                 pipeline_path: str,
                 model_type: str = 'autoencoder',
                 threshold: Optional[float] = None):
        """
        Initialize real-time detector.
        
        Args:
            model_path: Path to trained model
            pipeline_path: Path to preprocessing pipeline
            model_type: Type of model ('autoencoder', 'isolation_forest', 'one_class_svm', 'lof')
            threshold: Custom anomaly threshold
        """
        self.model_type = model_type
        self.threshold = threshold
        
        # Load model
        logger.info(f"Loading {model_type} model from {model_path}")
        self.model = self._load_model(model_path, model_type)
        
        # Load preprocessing pipeline
        logger.info(f"Loading preprocessing pipeline from {pipeline_path}")
        self.scaler = self._load_scaler(pipeline_path)
        
        # Initialize parser with feature names
        self.parser = ZeekLogParser()
        self.parser.load_feature_names(pipeline_path)
        
        # Statistics tracking
        self.stats = {
            'total_flows': 0,
            'anomalies_detected': 0,
            'processing_time_ms': [],
            'start_time': datetime.now()
        }
    
    def _load_model(self, model_path: str, model_type: str):
        """Load trained model."""
        model_path = Path(model_path)
        
        if model_type == 'autoencoder':
            return AnomalyAutoencoder.load(str(model_path))
        
        elif model_type in ['isolation_forest', 'one_class_svm', 'lof']:
            # Load sklearn model
            if model_type == 'isolation_forest':
                model = IsolationForestDetector()
            elif model_type == 'one_class_svm':
                model = OneClassSVMDetector()
            else:  # lof
                model = LOFDetector()
            
            model.load(str(model_path))
            return model
        
        else:
            raise ValueError(f"Unknown model type: {model_type}")
    
    def _load_scaler(self, pipeline_path: str):
        """Load feature scaler."""
        scaler_path = Path(pipeline_path) / 'scaler.pkl'
        
        if scaler_path.exists():
            return joblib.load(scaler_path)
        else:
            logger.warning(f"Scaler not found at {scaler_path}")
            return None
    
    def process_log_file(self, log_path: str) -> Tuple[pd.DataFrame, np.ndarray]:
        """
        Process Zeek log file and detect anomalies.
        
        Args:
            log_path: Path to conn.log file
            
        Returns:
            Tuple of (DataFrame with results, anomaly predictions)
        """
        start_time = time.time()
        
        # Parse and extract features
        logger.info(f"Processing log file: {log_path}")
        features = self.parser.parse_and_extract(log_path, align=True)
        
        if features.empty:
            logger.warning("No features extracted from log file")
            return pd.DataFrame(), np.array([])
        
        # Preprocess
        if self.scaler:
            features_scaled = pd.DataFrame(
                self.scaler.transform(features),
                columns=features.columns,
                index=features.index
            )
        else:
            features_scaled = features
        
        # Predict anomalies
        if hasattr(self.model, 'predict_anomaly'):
            predictions = self.model.predict_anomaly(features_scaled.values, self.threshold)
            scores = self.model.get_anomaly_scores(features_scaled.values)
        else:
            predictions = self.model.predict(features_scaled.values)
            scores = self.model.score_samples(features_scaled.values)
        
        # Create results DataFrame
        results = pd.DataFrame({
            'is_anomaly': predictions,
            'anomaly_score': scores
        }, index=features.index)
        
        # Update statistics
        processing_time = (time.time() - start_time) * 1000
        self.stats['total_flows'] += len(predictions)
        self.stats['anomalies_detected'] += predictions.sum()
        self.stats['processing_time_ms'].append(processing_time)
        
        logger.info(f"Processed {len(predictions)} flows in {processing_time:.2f}ms")
        logger.info(f"Detected {predictions.sum()} anomalies ({predictions.sum()/len(predictions)*100:.2f}%)")
        
        return results, predictions
    
    def monitor_log_file(self,
                        log_path: str,
                        interval_seconds: int = 5,
                        alert_callback: Optional[callable] = None):
        """
        Monitor Zeek log file for new entries (simulated real-time).
        
        Args:
            log_path: Path to conn.log file
            interval_seconds: Monitoring interval
            alert_callback: Function to call on anomaly detection
        """
        logger.info(f"Starting real-time monitoring of {log_path}")
        logger.info(f"Interval: {interval_seconds} seconds")
        
        last_position = 0
        
        try:
            while True:
                # Check for new lines in log
                with open(log_path, 'r') as f:
                    f.seek(last_position)
                    new_lines = f.readlines()
                    last_position = f.tell()
                
                if new_lines:
                    # Process new entries
                    # (In production, parse incremental logs)
                    logger.info(f"Found {len(new_lines)} new log entries")
                    
                    # For demo, reprocess entire file
                    results, predictions = self.process_log_file(log_path)
                    
                    # Trigger alerts for anomalies
                    if alert_callback and predictions.sum() > 0:
                        anomaly_indices = np.where(predictions == 1)[0]
                        for idx in anomaly_indices:
                            alert_callback(idx, results.iloc[idx])
                
                # Wait for next interval
                time.sleep(interval_seconds)
                
        except KeyboardInterrupt:
            logger.info("Monitoring stopped by user")
            self.print_statistics()
    
    def get_anomaly_report(self, results: pd.DataFrame, top_n: int = 10) -> str:
        """
        Generate anomaly report.
        
        Args:
            results: Results DataFrame
            top_n: Number of top anomalies to include
            
        Returns:
            Report string
        """
        anomalies = results[results['is_anomaly'] == 1].copy()
        anomalies = anomalies.sort_values('anomaly_score', ascending=False).head(top_n)
        
        report = f"""
Anomaly Detection Report
========================
Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

Summary:
  Total Flows: {len(results)}
  Anomalies Detected: {len(anomalies)} ({len(anomalies)/len(results)*100:.2f}%)
  
Top {min(top_n, len(anomalies))} Anomalies by Score:
"""
        
        for idx, (i, row) in enumerate(anomalies.iterrows(), 1):
            report += f"\n  {idx}. Flow #{i}: Score = {row['anomaly_score']:.4f}"
        
        return report
    
    def print_statistics(self):
        """Print detection statistics."""
        runtime = (datetime.now() - self.stats['start_time']).total_seconds()
        
        logger.info("\n" + "=" * 80)
        logger.info("DETECTION STATISTICS")
        logger.info("=" * 80)
        logger.info(f"Runtime: {runtime:.2f} seconds")
        logger.info(f"Total flows processed: {self.stats['total_flows']}")
        logger.info(f"Anomalies detected: {self.stats['anomalies_detected']}")
        logger.info(f"Anomaly rate: {self.stats['anomalies_detected']/max(self.stats['total_flows'],1)*100:.2f}%")
        
        if self.stats['processing_time_ms']:
            logger.info(f"Avg processing time: {np.mean(self.stats['processing_time_ms']):.2f}ms")
            logger.info(f"Max processing time: {np.max(self.stats['processing_time_ms']):.2f}ms")
            logger.info(f"Throughput: {self.stats['total_flows']/runtime:.2f} flows/second")
    
    def save_results(self, results: pd.DataFrame, output_path: str):
        """
        Save detection results.
        
        Args:
            results: Results DataFrame
            output_path: Output file path
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        results.to_csv(output_path, index=True)
        logger.info(f"Saved results to {output_path}")
    
    def generate_alerts(self, results: pd.DataFrame, severity_thresholds: Dict[str, float]) -> List[Dict]:
        """
        Generate alerts based on severity thresholds.
        
        Args:
            results: Results DataFrame
            severity_thresholds: Dict of {severity: min_score}
            
        Returns:
            List of alert dictionaries
        """
        alerts = []
        anomalies = results[results['is_anomaly'] == 1]
        
        for idx, row in anomalies.iterrows():
            score = row['anomaly_score']
            
            # Determine severity
            severity = 'LOW'
            for sev, threshold in sorted(severity_thresholds.items(), key=lambda x: x[1], reverse=True):
                if score >= threshold:
                    severity = sev
                    break
            
            alert = {
                'timestamp': datetime.now().isoformat(),
                'flow_id': idx,
                'anomaly_score': float(score),
                'severity': severity,
                'model': self.model_type
            }
            alerts.append(alert)
        
        return alerts


def alert_handler(flow_id: int, result: pd.Series):
    """Example alert handler."""
    logger.warning(f"ALERT! Anomaly detected in flow #{flow_id}")
    logger.warning(f"  Anomaly Score: {result['anomaly_score']:.4f}")


if __name__ == "__main__":
    # Example usage
    print("Testing RealTimeDetector...")
    
    # Check if models exist
    model_path = Path('models/autoencoder')
    pipeline_path = Path('data/processed/pipeline')
    
    if not model_path.exists():
        print(f"[SKIP] Model not found at {model_path}")
        print("       Train a model first with: python scripts/train_autoencoder.py")
    elif not pipeline_path.exists():
        print(f"[SKIP] Pipeline not found at {pipeline_path}")
        print("       Run preprocessing first with: python scripts/preprocess_data.py")
    else:
        try:
            # Create detector
            detector = RealTimeDetector(
                model_path=str(model_path),
                pipeline_path=str(pipeline_path),
                model_type='autoencoder'
            )
            
            # Create sample log if needed
            sample_log = Path('data/samples/sample_zeek_conn.log')
            if sample_log.exists():
                print(f"\nProcessing sample log...")
                results, predictions = detector.process_log_file(str(sample_log))
                
                print(f"\nResults:")
                print(f"  Flows: {len(results)}")
                print(f"  Anomalies: {predictions.sum()}")
                
                print("\n[OK] RealTimeDetector working correctly!")
            else:
                print("[SKIP] No sample log found")
                
        except Exception as e:
            print(f"[ERROR] {str(e)}")
