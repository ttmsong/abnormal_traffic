# Zeek IDS Integration Guide

## Overview

This guide explains how to integrate the trained anomaly detection models with Zeek IDS for real-time network monitoring.

## Architecture

```
Network Traffic
      ↓
  Zeek IDS (conn.log)
      ↓
ZeekLogParser (extract features)
      ↓
  Feature Preprocessing
      ↓
  Trained Model
      ↓
Anomaly Detection + Alerts
```

## Components

### 1. ZeekLogParser

Parses Zeek `conn.log` files and extracts features compatible with CICIDS2017 dataset.

**Key Features:**
- Supports TSV and JSON log formats
- Extracts 20+ network features
- Handles missing values and type conversions
- Aligns features with preprocessing pipeline

**Usage:**
```python
from src.zeek_integration.log_parser import ZeekLogParser

parser = ZeekLogParser()
parser.load_feature_names('data/processed/pipeline')
features = parser.parse_and_extract('path/to/conn.log')
```

### 2. RealTimeDetector

Applies trained models to Zeek logs for real-time anomaly detection.

**Key Features:**
- Supports all model types (Autoencoder, Isolation Forest, One-Class SVM, LOF)
- Real-time log monitoring
- Alert generation with severity levels
- Performance statistics tracking

**Usage:**
```python
from src.zeek_integration.real_time_detector import RealTimeDetector

detector = RealTimeDetector(
    model_path='models/autoencoder',
    pipeline_path='data/processed/pipeline',
    model_type='autoencoder'
)

results, predictions = detector.process_log_file('logs/zeek/conn.log')
```

## Quick Start

### Step 1: Install Zeek (Optional for Testing)

**On Linux:**
```bash
# Ubuntu/Debian
sudo apt-get install zeek

# CentOS/RHEL
sudo yum install zeek
```

**On Windows:**
Use WSL or Docker:
```bash
docker run -it --name zeek zeek/zeek
```

### Step 2: Generate Sample Logs

Without Zeek installed, you can test with the provided sample log:
```bash
# Sample log already created at:
#  data/samples/sample_zeek_conn.log
```

With Zeek installed:
```bash
# Capture live traffic
zeek -i eth0

# Process PCAP file
zeek -r traffic.pcap
```

### Step 3: Run Detection Demo

```bash
python scripts/zeek_demo.py \
    --model-path models/autoencoder \
    --pipeline-path data/processed/pipeline \
    --log-path data/samples/sample_zeek_conn.log \
    --output results/zeek_detections.csv
```

## Zeek Log Format

### conn.log Structure

| Field | Description | Used for Features |
|-------|-------------|-------------------|
| ts | Timestamp | ✗ |
| uid | Unique ID | ✗ |
| id.orig_h | Source IP | ✗ |
| id.orig_p | Source Port | ✗ |
| id.resp_h | Dest IP | ✗ |
| id.resp_p | Dest Port | ✗ |
| proto | Protocol | ✓ Protocol |
| duration | Connection duration | ✓ Flow Duration |
| orig_bytes | Bytes sent | ✓ Fwd Bytes |
| resp_bytes | Bytes received | ✓ Bwd Bytes |
| orig_pkts | Packets sent | ✓ Fwd Packets |
| resp_pkts | Packets received | ✓ Bwd Packets |
| history | Connection flags | ✓ Flag Counts |

### Feature Mapping

Zeek features are mapped to CICIDS2017 schema:

| CICIDS2017 Feature | Zeek Mapping |
|-------------------|--------------|
| Flow Duration | duration × 1,000,000 (to microseconds) |
| Total Fwd Packets | orig_pkts |
| Total Backward Packets | resp_pkts |
| Total Length of Fwd Packets | orig_bytes |
| Total Length of Bwd Packets | resp_bytes |
| Fwd Packet Length Mean | orig_bytes / orig_pkts |
| Bwd Packet Length Mean | resp_bytes / resp_pkts |
| Flow IAT Mean | duration / (orig_pkts + resp_pkts) |
| FIN Flag Count | count('F' in history) |
| SYN Flag Count | count('S' in history) |
| ACK Flag Count | count('A' in history) |

## Alert System

### Severity Levels

Alerts are classified based on anomaly score:

| Severity | Score Range | Action |
|----------|-------------|--------|
| LOW | 0.60 - 0.75 | Log only |
| MEDIUM | 0.75 - 0.90 | Log + Notify |
| HIGH | 0.90 - 1.00 | Log + Alert + Block (optional) |

### Alert Format

```json
{
  "timestamp": "2025-12-12T10:30:00",
  "flow_id": 123,
  "anomaly_score": 0.95,
  "severity": "HIGH",
  "model": "autoencoder",
  "source_ip": "192.168.1.100",
  "dest_ip": "93.184.216.34",
  "protocol": "tcp"
}
```

## Performance Considerations

### Throughput

Expected performance on modern hardware:

| Model | Flows/Second | Latency (ms) |
|-------|-------------|--------------|
| Autoencoder | 5,000-10,000 | 0.1-0.3 |
| Isolation Forest | 10,000-20,000 | 0.05-0.1 |
| One-Class SVM | 1,000-5,000 | 0.2-1.0 |
| LOF | 2,000-8,000 | 0.1-0.5 |

### Optimization Tips

1. **Batch Processing**: Process logs in batches instead of per-flow
2. **Feature Caching**: Cache computed features for similar flows
3. **Model Selection**: Use Isolation Forest for high-throughput scenarios
4. **Hardware**: Use GPU for Autoencoder inference (if TensorFlow GPU available)

## Deployment Options

### Option 1: Standalone Script

Run as a standalone monitoring script:

```bash
python scripts/zeek_demo.py \
    --log-path /var/log/zeek/conn.log \
    --model-type isolation_forest \
    --output /var/log/detections.csv
```

### Option 2: Zeek Plugin (Advanced)

Create custom Zeek script to call Python detector:

```zeek
# anomaly_detector.zeek
module AnomalyDetector;

event connection_state_remove(c: connection)
{
    # Call Python detector
    system_exec("python detect_anomaly.py " + c$uid);
}
```

### Option 3: Stream Processing (Production)

Use Apache Kafka or similar for production:

```
Zeek → Kafka → Python Consumer → Model → Alerts → SIEM
```

## Configuration

Edit `config/zeek_config.yaml`:

```yaml
zeek:
  log_path: "/var/log/zeek"
  log_file: "conn.log"
  
  monitoring:
    enabled: true
    interval_seconds: 5
    batch_size: 1000
  
  alerts:
    threshold: 0.8
    log_path: "logs/alerts.log"
    severity_levels:
      low: [0.6, 0.7]
      medium: [0.7, 0.85]
      high: [0.85, 1.0]
```

## Troubleshooting

### Issue: "No features extracted"

**Cause**: Empty or malformed log file

**Solution**:
- Verify log file format (TSV with proper headers)
- Check Zeek is running and generating logs
- Ensure file permissions

### Issue: "Model prediction slow"

**Cause**: Large batch size or CPU-only processing

**Solution**:
- Reduce batch size
- Enable GPU for Autoencoder
- Use faster model (Isolation Forest)

### Issue: "High false positive rate"

**Cause**: Threshold too low or model not trained on diverse data

**Solution**:
- Adjust threshold in config
- Retrain with more comprehensive normal traffic
- Use ensemble of models

## Example Workflow

### Complete Real-Time Monitoring Setup

```bash
# 1. Start Zeek on network interface
sudo zeek -i eth0 local

# 2. Monitor Zeek logs in real-time
python scripts/zeek_demo.py \
    --log-path /usr/local/zeek/logs/current/conn.log \
    --model-path models/lof \
    --model-type lof \
    --output results/live_detections.csv

# 3. View alerts
tail -f logs/alerts.log

# 4. Analyze results
python scripts/analyze_results.py results/live_detections.csv
```

## Advanced Features

### Custom Alert Handlers

```python
def custom_alert_handler(flow_id, result):
    """Send alert to external system."""
    if result['anomaly_score'] > 0.9:
        # Send to SIEM
        send_to_siem(flow_id, result)
        
        # Block IP (if enabled)
        block_ip(result['source_ip'])

detector.monitor_log_file(
    'conn.log',
    alert_callback=custom_alert_handler
)
```

### Model Ensemble

Combine multiple models for better accuracy:

```python
models = {
    'autoencoder': RealTimeDetector('models/autoencoder', ...),
    'isolation_forest': RealTimeDetector('models/baselines/isolationforest.pkl', ...),
    'lof': RealTimeDetector('models/baselines/lof.pkl', ...)
}

# Vote-based detection
votes = sum(model.predict(data) for model in models.values())
final_prediction = votes >= 2  # Majority voting
```

## Production Checklist

- [ ] Train models on production-representative data
- [ ] Set appropriate thresholds based on acceptable FPR
- [ ] Configure alert routing (email, SIEM, etc.)
- [ ] Set up log rotation for Zeek logs
- [ ] Monitor detector performance metrics
- [ ] Implement model retraining pipeline
- [ ] Test failover scenarios
- [ ] Document incident response procedures

## References

- [Zeek Documentation](https://docs.zeek.org/)
- [Zeek conn.log](https://docs.zeek.org/en/master/logs/conn.html)
- [CICIDS2017 Dataset](https://www.unb.ca/cic/datasets/ids-2017.html)

---

*Last Updated: December 2025*
