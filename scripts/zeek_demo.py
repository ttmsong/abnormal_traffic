"""
Zeek Integration Demo Script
=============================

Demonstrate real-time anomaly detection with Zeek logs.
"""

import sys
from pathlib import Path
import argparse

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from zeek_integration.real_time_detector import RealTimeDetector
import logging

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def main(args):
    """Main demo function."""
    
    logger.info("=" * 80)
    logger.info("ZEEK IDS INTEGRATION DEMO")
    logger.info("=" * 80)
    
    # Validate paths
    model_path = Path(args.model_path)
    pipeline_path = Path(args.pipeline_path)
    log_path = Path(args.log_path)
    
    if not model_path.exists():
        logger.error(f"Model not found: {model_path}")
        return 1
    
    if not pipeline_path.exists():
        logger.error(f"Pipeline not found: {pipeline_path}")
        return 1
    
    if not log_path.exists():
        logger.error(f"Log file not found: {log_path}")
        return 1
    
    # Create detector
    logger.info(f"\nInitializing detector with {args.model_type} model...")
    detector = RealTimeDetector(
        model_path=str(model_path),
        pipeline_path=str(pipeline_path),
        model_type=args.model_type
    )
    
    # Process log file
    logger.info(f"\nProcessing Zeek log: {log_path}")
    results, predictions = detector.process_log_file(str(log_path))
    
    # Generate report
    if len(results) > 0:
        report = detector.get_anomaly_report(results, top_n=args.top_n)
        print("\n" + report)
        
        # Generate alerts
        severity_thresholds = {
            'LOW': 0.6,
            'MEDIUM': 0.75,
            'HIGH': 0.9
        }
        
        alerts = detector.generate_alerts(results, severity_thresholds)
        
        if alerts:
            logger.info(f"\nGenerated {len(alerts)} alerts:")
            for alert in alerts[:10]:  # Show first 10
                logger.warning(f"  [{alert['severity']}] Flow #{alert['flow_id']}: Score={alert['anomaly_score']:.4f}")
        
        # Save results
        if args.output:
            detector.save_results(results, args.output)
    
    # Print statistics
    detector.print_statistics()
    
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Zeek IDS Integration Demo')
    parser.add_argument(
        '--model-path',
        type=str,
        default='models/autoencoder',
        help='Path to trained model'
    )
    parser.add_argument(
        '--pipeline-path',
        type=str,
        default='data/processed/pipeline',
        help='Path to preprocessing pipeline'
    )
    parser.add_argument(
        '--log-path',
        type=str,
        default='data/samples/sample_zeek_conn.log',
        help='Path to Zeek conn.log file'
    )
    parser.add_argument(
        '--model-type',
        type=str,
        choices=['autoencoder', 'isolation_forest', 'one_class_svm', 'lof'],
        default='autoencoder',
        help='Type of model to use'
    )
    parser.add_argument(
        '--output',
        type=str,
        help='Output file for results'
    )
    parser.add_argument(
        '--top-n',
        type=int,
        default=10,
        help='Number of top anomalies to show'
    )
    
    args = parser.parse_args()
    
    exit_code = main(args)
    sys.exit(exit_code)
