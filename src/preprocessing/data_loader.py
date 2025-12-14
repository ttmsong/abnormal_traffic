"""
Data Loader Module
==================

Handles loading and initial processing of CICIDS2017 dataset.
Supports loading from multiple CSV files and combining them.
"""

import os
import pandas as pd
import numpy as np
from pathlib import Path
from typing import List, Tuple, Optional, Dict
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DataLoader:
    """
    Loads and performs initial validation of CICIDS2017 dataset.
    """
    
    def __init__(self, data_path: str, config: Optional[Dict] = None):
        """
        Initialize DataLoader.
        
        Args:
            data_path: Path to directory containing CSV files
            config: Configuration dictionary (optional)
        """
        self.data_path = Path(data_path)
        self.config = config or {}
        self.df = None
        
    def load_csv_files(self, file_pattern: str = "*.csv") -> pd.DataFrame:
        """
        Load all CSV files matching the pattern from data_path.
        
        Args:
            file_pattern: Glob pattern for CSV files (default: "*.csv")
            
        Returns:
            Combined DataFrame from all CSV files
        """
        csv_files = list(self.data_path.glob(file_pattern))
        
        if not csv_files:
            raise FileNotFoundError(f"No CSV files found in {self.data_path}")
        
        logger.info(f"Found {len(csv_files)} CSV files to load")
        
        dataframes = []
        for csv_file in csv_files:
            logger.info(f"Loading {csv_file.name}...")
            try:
                # Try different encodings as CICIDS2017 may have encoding issues
                df = self._read_csv_with_fallback(csv_file)
                dataframes.append(df)
                logger.info(f"  Loaded {len(df)} records from {csv_file.name}")
            except Exception as e:
                logger.error(f"  Error loading {csv_file.name}: {str(e)}")
                continue
        
        if not dataframes:
            raise ValueError("No data could be loaded from CSV files")
        
        # Combine all dataframes
        self.df = pd.concat(dataframes, ignore_index=True)
        logger.info(f"Total records loaded: {len(self.df)}")
        logger.info(f"Total features: {len(self.df.columns)}")
        
        return self.df
    
    def _read_csv_with_fallback(self, filepath: Path) -> pd.DataFrame:
        """
        Try reading CSV with different encodings.
        
        Args:
            filepath: Path to CSV file
            
        Returns:
            DataFrame
        """
        encodings = ['utf-8', 'latin-1', 'iso-8859-1', 'cp1252']
        
        for encoding in encodings:
            try:
                df = pd.read_csv(filepath, encoding=encoding, low_memory=False)
                # Strip whitespace from column names
                df.columns = df.columns.str.strip()
                return df
            except UnicodeDecodeError:
                continue
            except Exception as e:
                raise e
        
        raise ValueError(f"Could not read {filepath} with any encoding")
    
    def get_basic_info(self) -> Dict:
        """
        Get basic information about the loaded dataset.
        
        Returns:
            Dictionary with dataset statistics
        """
        if self.df is None:
            raise ValueError("No data loaded. Call load_csv_files() first.")
        
        info = {
            'total_records': len(self.df),
            'total_features': len(self.df.columns),
            'memory_usage_mb': self.df.memory_usage(deep=True).sum() / 1024**2,
            'missing_values': self.df.isnull().sum().sum(),
            'duplicate_records': self.df.duplicated().sum(),
            'column_names': list(self.df.columns)
        }
        
        return info
    
    def identify_label_column(self) -> str:
        """
        Identify the label/target column in the dataset.
        Common names: 'Label', 'label', 'Attack', 'Class'
        
        Returns:
            Name of the label column
        """
        if self.df is None:
            raise ValueError("No data loaded. Call load_csv_files() first.")
        
        possible_labels = ['Label', 'label', ' Label', 'Attack', 'Class', 'Target']
        
        for col in possible_labels:
            if col in self.df.columns:
                logger.info(f"Found label column: '{col}'")
                return col
        
        # If not found, look for columns with few unique values
        for col in self.df.columns:
            if 'label' in col.lower() or 'class' in col.lower():
                logger.info(f"Found potential label column: '{col}'")
                return col
        
        raise ValueError("Could not identify label column")
    
    def get_label_distribution(self, label_col: str) -> pd.Series:
        """
        Get distribution of labels/classes.
        
        Args:
            label_col: Name of label column
            
        Returns:
            Series with value counts
        """
        if self.df is None:
            raise ValueError("No data loaded. Call load_csv_files() first.")
        
        distribution = self.df[label_col].value_counts()
        logger.info(f"\nLabel distribution:\n{distribution}")
        
        return distribution
    
    def split_normal_attack(self, label_col: str, 
                           normal_label: str = 'BENIGN') -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Split dataset into normal and attack traffic.
        
        Args:
            label_col: Name of label column
            normal_label: Label value for normal traffic (default: 'BENIGN')
            
        Returns:
            Tuple of (normal_df, attack_df)
        """
        if self.df is None:
            raise ValueError("No data loaded. Call load_csv_files() first.")
        
        # Handle case-insensitive matching and whitespace
        normal_mask = self.df[label_col].str.strip().str.upper() == normal_label.upper()
        
        normal_df = self.df[normal_mask].copy()
        attack_df = self.df[~normal_mask].copy()
        
        logger.info(f"Normal traffic records: {len(normal_df)} ({len(normal_df)/len(self.df)*100:.2f}%)")
        logger.info(f"Attack traffic records: {len(attack_df)} ({len(attack_df)/len(self.df)*100:.2f}%)")
        
        return normal_df, attack_df
    
    def sample_data(self, n_samples: int, random_state: int = 42) -> pd.DataFrame:
        """
        Get a random sample of the dataset for quick testing.
        
        Args:
            n_samples: Number of samples to get
            random_state: Random seed for reproducibility
            
        Returns:
            Sampled DataFrame
        """
        if self.df is None:
            raise ValueError("No data loaded. Call load_csv_files() first.")
        
        n_samples = min(n_samples, len(self.df))
        return self.df.sample(n=n_samples, random_state=random_state)
    
    def detect_problematic_columns(self) -> Dict[str, List[str]]:
        """
        Detect columns with potential issues.
        
        Returns:
            Dictionary with lists of problematic columns
        """
        if self.df is None:
            raise ValueError("No data loaded. Call load_csv_files() first.")
        
        problems = {
            'all_missing': [],
            'all_same': [],
            'infinite_values': [],
            'high_missing': []
        }
        
        for col in self.df.columns:
            # All missing
            if self.df[col].isnull().all():
                problems['all_missing'].append(col)
            
            # All same value
            elif self.df[col].nunique() == 1:
                problems['all_same'].append(col)
            
            # Infinite values
            elif self.df[col].dtype in ['float64', 'float32']:
                if np.isinf(self.df[col]).any():
                    problems['infinite_values'].append(col)
            
            # High missing (>50%)
            missing_pct = self.df[col].isnull().sum() / len(self.df)
            if missing_pct > 0.5:
                problems['high_missing'].append(col)
        
        # Log findings
        for problem_type, columns in problems.items():
            if columns:
                logger.warning(f"{problem_type}: {len(columns)} columns - {columns[:5]}")
        
        return problems
    
    def save_data(self, output_path: str, df: Optional[pd.DataFrame] = None):
        """
        Save DataFrame to CSV file.
        
        Args:
            output_path: Path to save CSV file
            df: DataFrame to save (default: self.df)
        """
        df_to_save = df if df is not None else self.df
        
        if df_to_save is None:
            raise ValueError("No data to save")
        
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        df_to_save.to_csv(output_path, index=False)
        logger.info(f"Data saved to {output_path}")


if __name__ == "__main__":
    # Example usage
    loader = DataLoader("data/raw")
    
    try:
        # Load data
        df = loader.load_csv_files()
        
        # Get basic info
        info = loader.get_basic_info()
        print(f"\nDataset Info:")
        for key, value in info.items():
            print(f"  {key}: {value}")
        
        # Identify label column
        label_col = loader.identify_label_column()
        
        # Get label distribution
        loader.get_label_distribution(label_col)
        
        # Detect problems
        problems = loader.detect_problematic_columns()
        
    except Exception as e:
        logger.error(f"Error: {str(e)}")
