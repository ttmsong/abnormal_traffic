"""
CICIDS2017 Dataset Downloader
==============================

Download CICIDS2017 dataset from official sources.
The dataset is large (~7 GB), so this may take some time.
"""

import os
import urllib.request
import zipfile
from pathlib import Path
from tqdm import tqdm
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DownloadProgressBar(tqdm):
    """Progress bar for downloads."""
    
    def update_to(self, b=1, bsize=1, tsize=None):
        """Update progress bar."""
        if tsize is not None:
            self.total = tsize
        self.update(b * bsize - self.n)


def download_url(url: str, output_path: str):
    """
    Download file from URL with progress bar.
    
    Args:
        url: URL to download from
        output_path: Path to save file
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    logger.info(f"Downloading from {url}")
    logger.info(f"Saving to {output_path}")
    
    with DownloadProgressBar(unit='B', unit_scale=True, miniters=1, desc=output_path.name) as t:
        urllib.request.urlretrieve(url, filename=output_path, reporthook=t.update_to)
    
    logger.info(f"Download complete!")


def extract_zip(zip_path: str, extract_to: str):
    """
    Extract ZIP file.
    
    Args:
        zip_path: Path to ZIP file
        extract_to: Directory to extract to
    """
    zip_path = Path(zip_path)
    extract_to = Path(extract_to)
    extract_to.mkdir(parents=True, exist_ok=True)
    
    logger.info(f"Extracting {zip_path} to {extract_to}")
    
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        # Get total size for progress bar
        total_size = sum(file.file_size for file in zip_ref.filelist)
        
        with tqdm(total=total_size, unit='B', unit_scale=True, desc='Extracting') as pbar:
            for file in zip_ref.filelist:
                zip_ref.extract(file, extract_to)
                pbar.update(file.file_size)
    
    logger.info(f"Extraction complete!")


def download_cicids2017_kaggle():
    """
    Instructions for downloading from Kaggle.
    Kaggle requires authentication, so this provides manual instructions.
    """
    print("\n" + "=" * 80)
    print("CICIDS2017 Dataset - Kaggle Download Instructions")
    print("=" * 80)
    print("\nOption 1: Download via Kaggle Website (Recommended)")
    print("-" * 80)
    print("1. Visit: https://www.kaggle.com/datasets/cicdataset/cicids2017")
    print("2. Click 'Download' button (requires Kaggle account)")
    print("3. Save to: data/raw/")
    print("4. Extract the ZIP files")
    print("\nOption 2: Download via Kaggle API")
    print("-" * 80)
    print("1. Install Kaggle API:")
    print("   pip install kaggle")
    print("\n2. Set up Kaggle API credentials:")
    print("   - Go to https://www.kaggle.com/settings")
    print("   - Click 'Create New API Token'")
    print("   - Place kaggle.json in ~/.kaggle/ (Linux/Mac) or %USERPROFILE%\\.kaggle\\ (Windows)")
    print("\n3. Download dataset:")
    print("   kaggle datasets download -d cicdataset/cicids2017 -p data/raw")
    print("\n4. Extract:")
    print("   python scripts/download_cicids2017.py --extract")
    print("\n" + "=" * 80)


def download_cicids2017_official():
    """
    Download from official UNB source.
    Note: Links may change or require registration.
    """
    print("\n" + "=" * 80)
    print("CICIDS2017 Dataset - Official Source")
    print("=" * 80)
    print("\nOfficial Website:")
    print("https://www.unb.ca/cic/datasets/ids-2017.html")
    print("\nNote: The official source may require:")
    print("  - Registration")
    print("  - Manual download through web interface")
    print("  - Agreement to terms of use")
    print("\nDataset Components:")
    print("  - Monday (BENIGN)")
    print("  - Tuesday (FTP-Patator, SSH-Patator)")
    print("  - Wednesday (DoS, DDoS, Heartbleed)")
    print("  - Thursday (Web Attacks, Infiltration)")
    print("  - Friday (Botnet, Port Scan, DDoS)")
    print("\nTotal Size: ~7 GB")
    print("=" * 80)


def download_sample_data():
    """
    Download a smaller sample dataset for testing.
    This creates synthetic data if no sample is available online.
    """
    print("\n" + "=" * 80)
    print("Creating Sample Data for Testing")
    print("=" * 80)
    
    # Import the test script to generate sample data
    import sys
    sys.path.insert(0, 'scripts')
    
    try:
        from test_preprocessing import create_sample_data
        
        logger.info("Generating synthetic sample data...")
        df = create_sample_data(n_samples=10000, n_features=20)
        
        # Save to data/raw
        output_path = Path('data/raw/sample_cicids2017.csv')
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_path, index=False)
        
        logger.info(f"Sample data saved to {output_path}")
        logger.info(f"Samples: {len(df)}, Features: {len(df.columns)}")
        logger.info("\nYou can test the preprocessing pipeline with:")
        logger.info("  python scripts/preprocess_data.py")
        
    except Exception as e:
        logger.error(f"Error creating sample data: {str(e)}")


def main():
    """Main function."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Download CICIDS2017 dataset')
    parser.add_argument(
        '--source',
        choices=['kaggle', 'official', 'sample'],
        default='kaggle',
        help='Download source (kaggle, official, or sample)'
    )
    parser.add_argument(
        '--extract',
        action='store_true',
        help='Extract ZIP files in data/raw/'
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        default='data/raw',
        help='Output directory for dataset'
    )
    
    args = parser.parse_args()
    
    if args.extract:
        # Extract existing ZIP files
        raw_path = Path(args.output_dir)
        zip_files = list(raw_path.glob('*.zip'))
        
        if not zip_files:
            logger.warning(f"No ZIP files found in {raw_path}")
            return
        
        for zip_file in zip_files:
            extract_zip(zip_file, raw_path)
        
        logger.info(f"\nExtracted {len(zip_files)} file(s)")
        return
    
    # Download based on source
    if args.source == 'kaggle':
        download_cicids2017_kaggle()
    elif args.source == 'official':
        download_cicids2017_official()
    elif args.source == 'sample':
        download_sample_data()


if __name__ == "__main__":
    main()
