# CICIDS2017 Dataset Download Guide

## Quick Start

### Option 1: Kaggle (Recommended - Fastest)

Kaggle has the complete CICIDS2017 dataset in an easy-to-download format.

#### Step 1: Get Kaggle Account
1. Sign up at [kaggle.com](https://www.kaggle.com/) (free)

#### Step 2: Download via Website (Easiest)
1. Visit: https://www.kaggle.com/datasets/cicdataset/cicids2017
2. Click **"Download"** button (23 GB compressed)
3. Save to `data/raw/` in this project
4. Extract the files

#### Step 3: Download via Kaggle API (Alternative)

```bash
# Install Kaggle API
pip install kaggle

# Set up credentials
# 1. Go to https://www.kaggle.com/settings
# 2. Click "Create New API Token"
# 3. Save kaggle.json to:
#    - Windows: C:\Users\<YourUser>\.kaggle\kaggle.json
#    - Linux/Mac: ~/.kaggle/kaggle.json

# Download dataset
kaggle datasets download -d cicdataset/cicids2017 -p data/raw

# Extract
python scripts/download_cicids2017.py --extract
```

---

### Option 2: Official Source (UNB)

Download from the University of New Brunswick (original source).

#### Steps:
1. Visit: https://www.unb.ca/cic/datasets/ids-2017.html
2. Scroll to **"Download"** section
3. May require registration or agreement to terms
4. Download all CSV files for each day:
   - Monday-WorkingHours.pcap_ISCX.csv
   - Tuesday-WorkingHours.pcap_ISCX.csv
   - Wednesday-workingHours.pcap_ISCX.csv
   - Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv
   - Thursday-WorkingHours-Afternoon-Infiltration.pcap_ISCX.csv
   - Friday-WorkingHours-Morning.pcap_ISCX.csv
   - Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv
   - Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv
5. Place all CSV files in `data/raw/`

---

### Option 3: Sample Data (For Testing)

Generate synthetic data to test the pipeline without downloading the full dataset.

```bash
python scripts/download_cicids2017.py --source sample
```

This creates a small sample dataset (~10,000 records) in `data/raw/sample_cicids2017.csv`

---

## Dataset Information

### Size
- **Compressed**: ~23 GB (ZIP)
- **Uncompressed**: ~7 GB (CSV files)
- **Total Records**: ~2.8 million flows

### Contents

| Day | CSV File | Attack Types | Size |
|-----|----------|--------------|------|
| Monday | Monday-WorkingHours.pcap_ISCX.csv | BENIGN only | ~500 MB |
| Tuesday | Tuesday-WorkingHours.pcap_ISCX.csv | FTP-Patator, SSH-Patator | ~450 MB |
| Wednesday | Wednesday-workingHours.pcap_ISCX.csv | DoS, DDoS, Heartbleed | ~700 MB |
| Thursday AM | Thursday-Morning-WebAttacks.pcap_ISCX.csv | Web Attack - Brute Force, XSS, SQL Injection | ~150 MB |
| Thursday PM | Thursday-Afternoon-Infiltration.pcap_ISCX.csv | Infiltration | ~100 MB |
| Friday AM | Friday-Morning.pcap_ISCX.csv | Botnet | ~200 MB |
| Friday PM 1 | Friday-Afternoon-DDos.pcap_ISCX.csv | DDoS | ~650 MB |
| Friday PM 2 | Friday-Afternoon-PortScan.pcap_ISCX.csv | Port Scan | ~900 MB |

### Attack Distribution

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

---

## After Downloading

### Verify Download

Check that files are in the correct location:

```bash
# Windows PowerShell
Get-ChildItem data\raw\*.csv

# Should show CSV files with sizes matching above
```

### Extract ZIP Files (if needed)

```bash
python scripts/download_cicids2017.py --extract
```

### Run Preprocessing

Once you have the CSV files in `data/raw/`, run:

```bash
python scripts/preprocess_data.py
```

This will:
1. Load all CSV files
2. Clean and engineer features
3. Split into train/validation/test sets
4. Save processed data to `data/processed/`

---

## Troubleshooting

### Download is too slow
- Use Kaggle website download (supports resume)
- Try downloading during off-peak hours
- Consider downloading just a subset of days for testing

### Not enough disk space
- Ensure you have at least 30 GB free (for compressed + uncompressed)
- Delete ZIP files after extraction if needed

### Memory issues during preprocessing
- The full dataset may require 16+ GB RAM
- Start with sample data or a single day's CSV file
- Use the `--save-sample` flag to create smaller datasets

### Encoding errors
- The preprocessing pipeline handles multiple encodings automatically
- If issues persist, check the CSV files aren't corrupted

---

## Alternative Sources

### AWS S3 (if available)
Some users have uploaded to S3 buckets - check research forums

### University Mirror Sites
Some universities mirror the dataset for research - check with your institution

### Research Collaboration
If for academic research, contact UNB directly for bulk access

---

## Citation

If you use CICIDS2017 in research, please cite:

```bibtex
@inproceedings{sharafaldin2018toward,
  title={Toward generating a new intrusion detection dataset and intrusion traffic characterization},
  author={Sharafaldin, Iman and Lashkari, Arash Habibi and Ghorbani, Ali A},
  booktitle={ICISSp},
  pages={108--116},
  year={2018}
}
```

---

## Need Help?

- Check project README: [README.md](../README.md)
- View theory documentation: [theory.md](theory.md)
- Open an issue on GitHub
- Contact project maintainer

---

*Last Updated: December 2025*
