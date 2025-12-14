# Network Anomaly Detection System

A comprehensive network intrusion detection system using deep learning (Autoencoder) and traditional machine learning methods, integrated with Zeek IDS for real-time monitoring.

## 📋 Overview

This project implements an anomaly-based network intrusion detection system that:
- Uses **Autoencoders** to learn patterns from normal network traffic
- Detects anomalies through reconstruction error analysis
- Compares performance with baseline methods (Isolation Forest, One-Class SVM)
- Integrates with **Zeek IDS** for real-time network monitoring
- Processes the **CICIDS2017** dataset for training and evaluation

## 🏗️ Architecture

```
┌─────────────────┐
│ Network Traffic │
└────────┬────────┘
         │
    ┌────▼────┐
    │ Zeek IDS│
    └────┬────┘
         │
    ┌────▼─────────┐
    │ Log Parser   │
    └────┬─────────┘
         │
    ┌────▼──────────────┐
    │ Feature Extractor │
    └────┬──────────────┘
         │
    ┌────▼────────┐
    │ Autoencoder │
    └────┬────────┘
         │
    ┌────▼──────────┐
    │ Anomaly Score │
    └────┬──────────┘
         │
    ┌────▼────┐
    │ Alerting│
    └─────────┘
```

## 🚀 Quick Start

### Prerequisites

- Python 3.8-3.10
- pip
- (Optional) CUDA-enabled GPU for faster training
- (Optional) Linux VM for Zeek IDS integration

### Installation

1. **Clone or navigate to the project directory**
   ```bash
   cd "c:\Users\Minh Song\Documents\abnormal_traffic"
   ```

2. **Create a virtual environment**
   ```bash
   python -m venv venv
   .\venv\Scripts\activate  # Windows
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

### Dataset Preparation

1. **Download CICIDS2017 dataset**
   - Visit: https://www.unb.ca/cic/datasets/ids-2017.html
   - Download CSV files
   - Place in `data/raw/` directory

2. **Preprocess data**
   ```bash
   python scripts/preprocess_data.py
   ```

## 📊 Usage

### 1. Train Autoencoder

```bash
python scripts/train_autoencoder.py --config config/config.yaml
```

### 2. Train Baseline Models

```bash
python scripts/train_baselines.py
```

### 3. Evaluate and Compare Models

```bash
python scripts/compare_models.py
```

### 4. Real-time Detection with Zeek

```bash
python src/zeek_integration/real_time_detector.py --log-path logs/zeek/conn.log
```

## 📁 Project Structure

```
abnormal_traffic/
├── data/                      # Dataset storage
│   ├── raw/                  # Original CICIDS2017 data
│   ├── processed/            # Preprocessed data
│   └── samples/              # Sample data
├── src/                      # Source code
│   ├── preprocessing/        # Data preprocessing
│   ├── models/              # Model implementations
│   ├── evaluation/          # Metrics and visualization
│   └── zeek_integration/    # Zeek IDS integration
├── models/                   # Saved trained models
├── results/                  # Evaluation results
├── config/                   # Configuration files
└── scripts/                  # Execution scripts
```

## 🎯 Key Features

### Anomaly Detection Methods

1. **Autoencoder (Deep Learning)**
   - Learns compressed representation of normal traffic
   - Detects anomalies via reconstruction error
   - Configurable architecture and hyperparameters

2. **Isolation Forest**
   - Tree-based anomaly detection
   - Fast and efficient
   - Works well with high-dimensional data

3. **One-Class SVM**
   - Support vector machine for novelty detection
   - Kernel-based approach
   - Good for small datasets

### Evaluation Metrics

- **Accuracy**: Overall correctness
- **Precision**: True positives / (True positives + False positives)
- **Recall**: True positives / (True positives + False negatives)
- **F1-Score**: Harmonic mean of precision and recall
- **False Positive Rate (FPR)**: False positives / (False positives + True negatives)
- **ROC-AUC**: Area under ROC curve

## 🔬 Theory Background

### What is an Autoencoder?

An autoencoder is a neural network that learns to compress data into a lower-dimensional representation and then reconstruct it. For anomaly detection:

1. **Train on normal traffic only** - The model learns patterns of normal behavior
2. **Calculate reconstruction error** - Anomalies will have high reconstruction error
3. **Set threshold** - Values above threshold are classified as anomalies

### Why Zeek IDS?

Zeek (formerly Bro) is a powerful network security monitor that:
- Generates detailed logs of network activity
- Provides structured, parseable output
- Supports real-time and offline analysis
- Integrates well with custom analysis tools

## 📈 Performance Expectations

Based on CICIDS2017 dataset evaluation:

| Model | Accuracy | Precision | Recall | F1-Score | FPR |
|-------|----------|-----------|--------|----------|-----|
| Autoencoder | ~95%+ | ~93%+ | ~96%+ | ~94%+ | <5% |
| Isolation Forest | ~92%+ | ~89%+ | ~93%+ | ~91%+ | <8% |
| One-Class SVM | ~90%+ | ~87%+ | ~91%+ | ~89%+ | <10% |

*Note: Actual performance depends on hyperparameter tuning and feature selection*

## 🛠️ Configuration

Edit `config/config.yaml` to customize:
- Data paths
- Feature selection
- Model hyperparameters
- Training parameters
- Evaluation thresholds

## 📝 Documentation

- **Theory**: See `docs/theory.md` for detailed explanations
- **API**: See `docs/api.md` for code documentation
- **Notebooks**: Explore `notebooks/` for interactive analysis

## 🐛 Troubleshooting

### Common Issues

1. **Memory Error during training**
   - Reduce batch size in config
   - Use data sampling for initial tests

2. **Slow training**
   - Enable GPU acceleration (CUDA)
   - Reduce number of epochs
   - Use smaller model architecture

3. **High False Positive Rate**
   - Adjust anomaly threshold
   - Retrain with more diverse normal traffic
   - Improve feature engineering

## 🤝 Contributing

Feel free to submit issues and enhancement requests!

## 📄 License

This project is for educational and research purposes.

## 📚 References

- CICIDS2017 Dataset: https://www.unb.ca/cic/datasets/ids-2017.html
- Zeek IDS: https://zeek.org/
- Autoencoder Paper: Hinton, G. E., & Salakhutdinov, R. R. (2006)

## 👤 Author

**Minh Song**

---

*Last Updated: December 2025*
