"""
Zeek Log Parser
===============

Parse Zeek IDS connection logs and extract features for anomaly detection.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Union
import logging
import re

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ZeekLogParser:
    """
    Parser for Zeek conn.log files.
    Extracts and transforms features to match CICIDS2017 format.
    """
    
    # Zeek conn.log field mapping
    ZEEK_FIELDS = [
        'ts', 'uid', 'id.orig_h', 'id.orig_p', 'id.resp_h', 'id.resp_p',
        'proto', 'service', 'duration', 'orig_bytes', 'resp_bytes',
        'conn_state', 'local_orig', 'local_resp', 'missed_bytes',
        'history', 'orig_pkts', 'orig_ip_bytes', 'resp_pkts', 'resp_ip_bytes',
        'tunnel_parents'
    ]
    
    def __init__(self, feature_names: Optional[List[str]] = None):
        """
        Initialize parser.
        
        Args:
            feature_names: Expected feature names from preprocessing pipeline
        """
        self.feature_names = feature_names
        self.connection_cache = {}
    
    def parse_log_file(self, log_path: str, format: str = 'tsv') -> pd.DataFrame:
        """
        Parse Zeek conn.log file.
        
        Args:
            log_path: Path to conn.log file
            format: Log format ('tsv' or 'json')
            
        Returns:
            DataFrame with parsed logs
        """
        log_path = Path(log_path)
        
        if not log_path.exists():
            raise FileNotFoundError(f"Log file not found: {log_path}")
        
        logger.info(f"Parsing Zeek log: {log_path}")
        
        if format == 'tsv':
            df = self._parse_tsv_log(log_path)
        elif format == 'json':
            df = self._parse_json_log(log_path)
        else:
            raise ValueError(f"Unsupported format: {format}")
        
        logger.info(f"Parsed {len(df)} connections")
        
        return df
    
    def _parse_tsv_log(self, log_path: Path) -> pd.DataFrame:
        """Parse TSV format Zeek log."""
        records = []
        field_names = None
        
        with open(log_path, 'r') as f:
            for line in f:
                line = line.strip()
                
                # Skip comments and metadata
                if line.startswith('#'):
                    # Check for field definitions
                    if line.startswith('#fields'):
                        field_names = line.split('\t')[1:]
                    continue
                
                if not line:
                    continue
                
                # Parse data line
                values = line.split('\t')
                
                if field_names and len(values) == len(field_names):
                    record = dict(zip(field_names, values))
                    records.append(record)
        
        if not records:
            logger.warning("No records found in log file")
            return pd.DataFrame()
        
        df = pd.DataFrame(records)
        
        # Convert types
        df = self._convert_types(df)
        
        return df
    
    def _parse_json_log(self, log_path: Path) -> pd.DataFrame:
        """Parse JSON format Zeek log."""
        df = pd.read_json(log_path, lines=True)
        return self._convert_types(df)
    
    def _convert_types(self, df: pd.DataFrame) -> pd.DataFrame:
        """Convert column types."""
        # Numeric conversions
        numeric_cols = [
            'ts', 'duration', 'orig_bytes', 'resp_bytes',
            'missed_bytes', 'orig_pkts', 'orig_ip_bytes',
            'resp_pkts', 'resp_ip_bytes'
        ]
        
        for col in numeric_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce')
        
        # Replace Zeek's '-' placeholders with NaN
        df = df.replace('-', np.nan)
        
        return df
    
    def extract_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Extract features from Zeek logs matching CICIDS2017 format.
        
        Args:
            df: DataFrame with parsed Zeek logs
            
        Returns:
            DataFrame with extracted features
        """
        logger.info("Extracting features from Zeek logs...")
        
        features = pd.DataFrame()
        
        # Flow-based features
        features['Flow Duration'] = df['duration'].fillna(0) * 1000000  # Convert to microseconds
        
        # Packet counts
        features['Total Fwd Packets'] = df['orig_pkts'].fillna(0)
        features['Total Backward Packets'] = df['resp_pkts'].fillna(0)
        
        # Byte counts
        features['Total Length of Fwd Packets'] = df['orig_bytes'].fillna(0)
        features['Total Length of Bwd Packets'] = df['resp_bytes'].fillna(0)
        
        # Packet size statistics
        features['Fwd Packet Length Mean'] = self._safe_divide(
            df['orig_bytes'], df['orig_pkts']
        )
        features['Bwd Packet Length Mean'] = self._safe_divide(
            df['resp_bytes'], df['resp_pkts']
        )
        
        # Flow Inter-Arrival Time (approximation)
        features['Flow IAT Mean'] = self._safe_divide(
            df['duration'] * 1000000, df['orig_pkts'] + df['resp_pkts']
        )
        
        # Protocol-based features
        features['Protocol'] = df['proto'].map({'tcp': 6, 'udp': 17, 'icmp': 1}).fillna(0)
        
        # Connection state features
        features['Fwd PSH Flags'] = df['history'].str.count('P').fillna(0)
        features['Fwd URG Flags'] = df['history'].str.count('U').fillna(0)
        features['FIN Flag Count'] = df['history'].str.count('F').fillna(0)
        features['SYN Flag Count'] = df['history'].str.count('S').fillna(0)
        features['RST Flag Count'] = df['history'].str.count('R').fillna(0)
        features['ACK Flag Count'] = df['history'].str.count('A').fillna(0)
        
        # Active/Idle times (approximations based on duration)
        features['Active Mean'] = df['duration'].fillna(0) * 1000000 * 0.7  # Estimate
        features['Idle Mean'] = df['duration'].fillna(0) * 1000000 * 0.3
        
        # Additional derived features
        features['Flow Bytes/s'] = self._safe_divide(
            df['orig_bytes'] + df['resp_bytes'], df['duration']
        )
        features['Flow Packets/s'] = self._safe_divide(
            df['orig_pkts'] + df['resp_pkts'], df['duration']
        )
        features['Fwd Packets/s'] = self._safe_divide(df['orig_pkts'], df['duration'])
        features['Bwd Packets/s'] = self._safe_divide(df['resp_pkts'], df['duration'])
        
        # Clean up
        features = features.fillna(0)
        features = features.replace([np.inf, -np.inf], 0)
        
        logger.info(f"Extracted {len(features.columns)} features from {len(features)} flows")
        
        return features
    
    def _safe_divide(self, numerator, denominator):
        """Safe division avoiding divide by zero."""
        result = numerator / denominator
        return result.replace([np.inf, -np.inf], 0).fillna(0)
    
    def align_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Align features to match preprocessing pipeline.
        
        Args:
            df: DataFrame with extracted features
            
        Returns:
            DataFrame with aligned features
        """
        if self.feature_names is None:
            logger.warning("No feature names provided, returning as-is")
            return df
        
        # Create DataFrame with expected features
        aligned = pd.DataFrame(0, index=df.index, columns=self.feature_names)
        
        # Copy over matching features
        for col in self.feature_names:
            if col in df.columns:
                aligned[col] = df[col]
        
        logger.info(f"Aligned features: {len(aligned.columns)} features")
        
        return aligned
    
    def parse_and_extract(self, log_path: str, 
                         align: bool = True) -> pd.DataFrame:
        """
        Parse log file and extract features in one step.
        
        Args:
            log_path: Path to conn.log file
            align: Whether to align features with pipeline
            
        Returns:
            DataFrame with extracted features
        """
        # Parse log
        df_parsed = self.parse_log_file(log_path)
        
        if df_parsed.empty:
            return pd.DataFrame()
        
        # Extract features
        df_features = self.extract_features(df_parsed)
        
        # Align if requested
        if align and self.feature_names:
            df_features = self.align_features(df_features)
        
        return df_features
    
    def load_feature_names(self, pipeline_dir: str):
        """
        Load feature names from preprocessing pipeline.
        
        Args:
            pipeline_dir: Directory containing pipeline artifacts
        """
        features_path = Path(pipeline_dir) / 'features.txt'
        
        if features_path.exists():
            with open(features_path, 'r') as f:
                self.feature_names = [line.strip() for line in f]
            logger.info(f"Loaded {len(self.feature_names)} feature names from pipeline")
        else:
            logger.warning(f"Feature names file not found: {features_path}")


if __name__ == "__main__":
    # Example usage
    print("Testing ZeekLogParser...")
    
    # Create sample Zeek log format
    sample_log = """#separator \\x09
#set_separator	,
#empty_field	(empty)
#unset_field	-
#path	conn
#fields	ts	uid	id.orig_h	id.orig_p	id.resp_h	id.resp_p	proto	service	duration	orig_bytes	resp_bytes	conn_state	local_orig	local_resp	missed_bytes	history	orig_pkts	orig_ip_bytes	resp_pkts	resp_ip_bytes	tunnel_parents
1638360000.123	CHhAvVGS1DHFjwGM9	192.168.1.100	49301	93.184.216.34	80	tcp	http	1.234	512	2048	SF	-	-	0	ShADadFf	10	1024	15	3072	-
1638360001.456	C4J4Th3PJpwUYZZ6g	192.168.1.101	54321	8.8.8.8	53	udp	dns	0.045	64	128	SF	-	-	0	Dd	2	128	2	192	-
"""
    
    # Save sample log
    from pathlib import Path
    sample_path = Path('data/samples/sample_zeek_conn.log')
    sample_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(sample_path, 'w') as f:
        f.write(sample_log)
    
    # Test parser
    parser = ZeekLogParser()
    
    # Parse log
    df = parser.parse_log_file(str(sample_path))
    print(f"\n1. Parsed {len(df)} connections")
    print(f"   Columns: {list(df.columns[:5])}...")
    
    # Extract features
    features = parser.extract_features(df)
    print(f"\n2. Extracted {len(features.columns)} features")
    print(f"   Features: {list(features.columns[:5])}...")
    
    print("\n[OK] ZeekLogParser working correctly!")
