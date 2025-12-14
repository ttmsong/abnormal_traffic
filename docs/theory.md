# Theory and Background Documentation

## Table of Contents
1. [Anomaly Detection in Network Security](#anomaly-detection-in-network-security)
2. [Autoencoder Architecture](#autoencoder-architecture)
3. [Zeek IDS Overview](#zeek-ids-overview)
4. [CICIDS2017 Dataset](#cicids2017-dataset)

---

## Anomaly Detection in Network Security

### What is Anomaly Detection?

Anomaly detection identifies patterns in data that do not conform to expected behavior. In network security, it helps detect:
- **Unknown attacks** (zero-day exploits)
- **Policy violations**
- **Abnormal user behavior**
- **System malfunctions**

### Types of Anomaly Detection

#### 1. **Supervised Learning**
- Requires labeled data (normal + attacks)
- Examples: Random Forest, Neural Networks, SVM
- **Pros**: High accuracy on known attacks
- **Cons**: Cannot detect novel attacks

#### 2. **Unsupervised Learning**
- Learns from normal data only
- Examples: Autoencoder, Isolation Forest, One-Class SVM
- **Pros**: Can detect novel attacks
- **Cons**: Higher false positive rate

#### 3. **Semi-Supervised Learning**
- Combines both approaches
- Train on normal data, validate with labeled attacks
- **Best of both worlds**

### Why Unsupervised for Network Security?

1. **New Attacks Emerge Daily**: Supervised methods can't detect what they haven't seen
2. **Labeling is Expensive**: Getting labeled attack data is difficult and time-consuming
3. **Imbalanced Data**: Attacks are rare compared to normal traffic (typically <1%)
4. **Concept Drift**: Network behavior changes over time

---

## Autoencoder Architecture

### What is an Autoencoder?

An autoencoder is a neural network that learns to compress data and then reconstruct it. It consists of:

```
Input → Encoder → Latent Space → Decoder → Output
```

### Architecture Components

#### 1. **Encoder**
- Compresses input into latent representation
- Multiple layers with decreasing dimensions
- Learns important features automatically

```
Input (78 features)
    ↓
Dense(64, relu)
    ↓
Dense(32, relu)
    ↓
Dense(16, relu)
    ↓
Latent (4 features)
```

#### 2. **Latent Space (Bottleneck)**
- Compressed representation of input
- Forces network to learn essential features
- Dimensionality reduction

#### 3. **Decoder**
- Reconstructs original input from latent representation
- Mirror of encoder (symmetric)

```
Latent (4 features)
    ↓
Dense(16, relu)
    ↓
Dense(32, relu)
    ↓
Dense(64, relu)
    ↓
Output (78 features)
```

### Training Process

1. **Input**: Normal network traffic only
2. **Forward Pass**: Encode → Decode
3. **Loss**: Mean Squared Error (MSE) between input and output
4. **Backpropagation**: Adjust weights to minimize loss
5. **Result**: Network learns to reconstruct normal traffic

### Anomaly Detection with Autoencoder

**Key Insight**: The autoencoder learns to reconstruct *normal* traffic well. Attack traffic will have high reconstruction error.

#### Reconstruction Error

```
error = mean((input - output)²)
```

#### Decision Process

```python
if reconstruction_error > threshold:
    classify as "ATTACK"
else:
    classify as "NORMAL"
```

#### Setting the Threshold

1. Train autoencoder on normal traffic
2. Calculate reconstruction errors on validation set
3. Set threshold at 95th percentile (or based on desired FPR)

### Advantages of Autoencoders

✅ **Detect novel attacks** - Not limited to known patterns  
✅ **Automatic feature learning** - No manual feature engineering  
✅ **Handles high-dimensional data** - Scalable to many features  
✅ **Non-linear relationships** - Captures complex patterns  
✅ **Unsupervised** - No need for labeled attack data  

### Disadvantages

❌ **Requires tuning** - Architecture and hyperparameters  
❌ **Computational cost** - Training can be slow  
❌ **Interpretability** - "Black box" model  
❌ **False positives** - Novel normal behavior may trigger alerts  

---

## Zeek IDS Overview

### What is Zeek?

Zeek (formerly Bro) is a powerful network security monitoring tool that:
- **Analyzes network traffic** in real-time
- **Generates structured logs** of network activity
- **Supports custom analysis** through scripting
- **Detects attacks** and policy violations

### Architecture

```
Network Traffic
    ↓
Packet Capture (libpcap)
    ↓
Zeek Event Engine
    ↓
Policy Scripts
    ↓
Logs & Alerts
```

### Key Log Files

#### 1. **conn.log** - Connection Summary
- Duration, bytes transferred, packets
- Source/destination IPs and ports
- Connection state
- **Most important for ML**

#### 2. **dns.log** - DNS Queries
- Domain name lookups
- Useful for detecting C&C communication

#### 3. **http.log** - HTTP Transactions
- URLs, user agents, response codes
- Detects web attacks

#### 4. **ssl.log** - SSL/TLS Connections
- Certificate information
- Encryption parameters

### Zeek conn.log Features

| Field | Description | ML Relevance |
|-------|-------------|--------------|
| `ts` | Timestamp | Timing analysis |
| `id.orig_h` | Source IP | Flow identification |
| `id.orig_p` | Source port | Service identification |
| `id.resp_h` | Destination IP | Target analysis |
| `id.resp_p` | Destination port | Service identification |
| `proto` | Protocol (tcp/udp/icmp) | Protocol analysis |
| `duration` | Connection duration | ⭐ Feature |
| `orig_bytes` | Bytes from source | ⭐ Feature |
| `resp_bytes` | Bytes to source | ⭐ Feature |
| `conn_state` | Connection state | ⭐ Feature |
| `orig_pkts` | Packets from source | ⭐ Feature |
| `resp_pkts` | Packets to source | ⭐ Feature |

### Integration with ML

1. **Zeek generates logs** from network traffic
2. **Parse logs** to extract features
3. **Map features** to CICIDS2017 schema
4. **Apply trained model** to get anomaly score
5. **Generate alerts** for high-risk connections

---

## CICIDS2017 Dataset

### Overview

The Canadian Institute for Cybersecurity Intrusion Detection System (CICIDS2017) dataset is a benchmark for network intrusion detection research.

- **Created**: 2017 by University of New Brunswick
- **Duration**: 5 days of network traffic
- **Size**: ~2.8 million flows, ~7 GB
- **Format**: CSV files with 80+ features
- **Labels**: 15 attack types + benign traffic

### Attack Types Included

| Day | Attack Types |
|-----|--------------|
| Monday | **Benign** (normal activity) |
| Tuesday | **FTP-Patator**, **SSH-Patator** (brute force) |
| Wednesday | **DoS**, **DDoS**, **Heartbleed** |
| Thursday | **Web Attacks**, **Infiltration** |
| Friday | **Botnet**, **Port Scan**, **DDoS** |

### Feature Categories

#### 1. **Flow-Based Features**
- Duration, packet counts, byte counts
- Inter-arrival times (IAT)

#### 2. **Packet Size Features**
- Mean, std, max, min packet sizes
- Separate for forward/backward directions

#### 3. **Flag Statistics**
- SYN, ACK, FIN, RST, PSH, URG counts
- Important for detecting scans and attacks

#### 4. **Timing Features**
- Flow IAT, active/idle times
- Subflow characteristics

#### 5. **Protocol Features**
- Down/up ratio
- Average packet size

### Key Statistics

```
Total Flows: 2,830,743
  Benign:    2,273,097 (80.3%)
  Attack:      557,646 (19.7%)

Features: 78 (after removing metadata)
File Size: ~7 GB uncompressed
```

### Common Issues

1. **Missing Values**: Some features have NaN
2. **Infinite Values**: Division by zero in some calculations
3. **Encoding Issues**: CSV files may have encoding problems
4. **Class Imbalance**: Some attacks have very few samples
5. **Large File Size**: May not fit in memory

### Preprocessing Requirements

✅ Handle missing/infinite values  
✅ Remove non-predictive features (IPs, ports, timestamps)  
✅ Remove constant/zero-variance features  
✅ Normalize/standardize features  
✅ Balance classes (if using supervised learning)  
✅ Split into train/validation/test sets  

### Label Distribution Example

```
BENIGN              2,273,097 (80.3%)
DoS Hulk              231,073 (8.2%)
PortScan              158,930 (5.6%)
DDoS                  128,027 (4.5%)
DoS GoldenEye          10,293 (0.4%)
FTP-Patator             7,938 (0.3%)
SSH-Patator             5,897 (0.2%)
DoS slowloris           5,796 (0.2%)
DoS Slowhttptest        5,499 (0.2%)
Bot                     1,966 (0.1%)
Web Attack - Brute Force  1,507 (0.1%)
Web Attack - XSS          652 (0.0%)
Infiltration              36 (0.0%)
Web Attack - SQL Injection 21 (0.0%)
Heartbleed                11 (0.0%)
```

### Download Links

- **Official**: https://www.unb.ca/cic/datasets/ids-2017.html
- **Kaggle**: https://www.kaggle.com/datasets/cicdataset/cicids2017

---

## Comparison: Traditional vs ML-Based IDS

### Signature-Based (Snort, Suricata)
✅ Fast and efficient  
✅ Low false positive rate  
✅ Well-understood  
❌ Cannot detect novel attacks  
❌ Requires constant signature updates  

### Anomaly-Based (Autoencoder, Isolation Forest)
✅ Detects novel/unknown attacks  
✅ Adapts to changing patterns  
✅ Less maintenance (no signature updates)  
❌ Higher false positive rate  
❌ Requires training data  
❌ Computationally intensive  

### Hybrid Approach (Recommended)
Use both:
1. **Signature-based** for known threats (fast, accurate)
2. **Anomaly-based** for unknown threats (comprehensive)
3. **Alert correlation** to reduce false positives

---

## Performance Metrics

### Confusion Matrix

```
                Predicted
              Normal | Attack
Actual Normal   TN   |   FP
       Attack   FN   |   TP
```

### Key Metrics

**Accuracy** = (TP + TN) / Total  
**Precision** = TP / (TP + FP) - "How many detected attacks are real?"  
**Recall** = TP / (TP + FN) - "How many real attacks did we detect?"  
**F1-Score** = 2 × (Precision × Recall) / (Precision + Recall)  
**FPR** = FP / (FP + TN) - "False alarm rate"  

### Trade-offs

- **Lower threshold** → Higher recall, higher FPR (more alerts)
- **Higher threshold** → Lower recall, lower FPR (fewer alerts)

Choose based on use case:
- **Critical systems**: Favor recall (detect all attacks, tolerate false alarms)
- **Production networks**: Balance (minimize disruption from false alarms)

---

## References

1. Sharafaldin, I., Lashkari, A. H., & Ghorbani, A. A. (2018). "Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic Characterization"
2. Hinton, G. E., & Salakhutdinov, R. R. (2006). "Reducing the Dimensionality of Data with Neural Networks"
3. Zeek Documentation: https://docs.zeek.org/
4. CICIDS2017: https://www.unb.ca/cic/datasets/ids-2017.html

---

*Last Updated: December 2025*
