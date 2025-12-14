# Quick Start Guide: Training on CICIDS2017

## Current Status

You're ready to train models, but need the CICIDS2017 dataset first.

## Option 1: Quick Demo with Sample Data (Recommended First Step)

Test the entire pipeline with synthetic data before downloading the large dataset.

### Step 1: Generate Sample Data
```bash
python scripts/download_cicids2017.py --source sample
```
This creates ~10,000 synthetic samples in `data/raw/sample_cicids2017.csv`

### Step 2: Preprocess Sample Data
```bash
python scripts/preprocess_data.py
```

### Step 3: Train Autoencoder
```bash
python scripts/train_autoencoder.py
```

### Step 4: View Results
Check `results/` directory for:
- `training_history.png` - Training loss curves
- `error_distribution.png` - Reconstruction error distributions
- `autoencoder_metrics.json` - Performance metrics

---

## Option 2: Download Real CICIDS2017 Dataset

### Method A: Kaggle Website (Easiest)

1. **Create Kaggle Account** (free)
   - Visit: https://www.kaggle.com/

2. **Download Dataset**
   - Go to: https://www.kaggle.com/datasets/cicdataset/cicids2017
   - Click **"Download"** button
   - File size: ~23 GB compressed

3. **Extract to Project**
   - Extract all CSV files to: `data/raw/`
   - You should have files like:
     - `Monday-WorkingHours.pcap_ISCX.csv`
     - `Tuesday-WorkingHours.pcap_ISCX.csv`
     - etc.

### Method B: Kaggle API (Automated)

```bash
# Install Kaggle API
pip install kaggle

# Set up credentials
# 1. Go to https://www.kaggle.com/settings
# 2. Click "Create New API Token"
# 3. Save kaggle.json to: %USERPROFILE%\.kaggle\kaggle.json

# Download dataset
kaggle datasets download -d cicdataset/cicids2017 -p data/raw

# Extract
python scripts/download_cicids2017.py --extract
```

### Method C: Official Source (UNB)

Visit: https://www.unb.ca/cic/datasets/ids-2017.html

---

## Full Pipeline (After Getting Dataset)

### Step 1: Verify Dataset
```bash
# Check CSV files are in data/raw/
dir data\raw\*.csv
```

### Step 2: Preprocess Data
```bash
# This will take some time (~10-30 minutes depending on your machine)
python scripts/preprocess_data.py

# Expected output in data/processed/:
# - X_train.csv, y_train.csv
# - X_val.csv, y_val.csv
# - X_test.csv, y_test.csv
# - metadata.json
# - pipeline/ (scaler and features)
```

### Step 3: Train Autoencoder
```bash
# Train with default configuration
python scripts/train_autoencoder.py

# Or customize training
python scripts/train_autoencoder.py --config config/config.yaml --plot
```

### Step 4: Train Baseline Models (Optional)
```bash
python scripts/train_baselines.py
```

### Step 5: Compare All Models
```bash
python scripts/compare_models.py
```

---

## Configuration

Edit `config/config.yaml` to customize:

```yaml
# Autoencoder architecture
autoencoder:
  architecture:
    encoding_dims: [64, 32, 16, 8]
    latent_dim: 4
  
  training:
    epochs: 100
    batch_size: 256
    learning_rate: 0.001
    
  anomaly_threshold: 0.95  # 95th percentile
```

---

## Troubleshooting

### "Not enough memory"
- Reduce batch size in `config/config.yaml`
- Process one day's CSV at a time
- Use sample data for testing

### "Training too slow"
- Enable GPU if available
- Reduce number of epochs
- Use smaller architecture

### "High false positive rate"
- Adjust `anomaly_threshold` in config
- Retrain with more normal traffic data
- Try different preprocessing methods

---

## Expected Timeline

| Task | Time (Full Dataset) | Time (Sample) |
|------|---------------------|---------------|
| Download | 1-3 hours | 1 second |
| Preprocessing | 10-30 minutes | 10 seconds |
| Autoencoder Training | 20-60 minutes | 2 minutes |
| Baseline Training | 5-15 minutes | 30 seconds |
| Evaluation | 2-5 minutes | 10 seconds |
| **Total** | **~2-4 hours** | **~3 minutes** |

---

## System Requirements

### Minimum
- RAM: 8 GB
- Disk Space: 30 GB
- CPU: 4 cores

### Recommended
- RAM: 16 GB
- Disk Space: 50 GB
- CPU: 8 cores
- GPU: CUDA-enabled (optional, for faster training)

---

## Current Project Status

✅ **Completed:**
- [x] Project structure
- [x] Preprocessing pipeline
- [x] Autoencoder model
- [x] Baseline models
- [x] Training scripts
- [x] Test scripts

⏳ **Next Steps:**
1. Get CICIDS2017 dataset (or use sample data)
2. Run preprocessing
3. Train models
4. Evaluate and compare
5. Integrate with Zeek IDS (Phase 5)

---

## Quick Commands Reference

```bash
# Generate sample data
python scripts/download_cicids2017.py --source sample

# Test preprocessing
python scripts/test_preprocessing.py

# Test autoencoder
python scripts/test_autoencoder.py

# Preprocess full dataset
python scripts/preprocess_data.py

# Train autoencoder
python scripts/train_autoencoder.py

# Train baselines
python scripts/train_baselines.py

# Compare models
python scripts/compare_models.py

# Run tests
pytest tests/ -v
```

---

## Getting Help

- Check logs in `logs/` directory
- Review `docs/theory.md` for background
- Review `docs/dataset_download.md` for download help
- Check configuration in `config/config.yaml`

---

*Generated: December 2025*
