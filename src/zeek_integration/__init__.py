"""
Zeek Integration Module
========================

Handles parsing Zeek IDS logs and real-time anomaly detection.
"""

from .log_parser import ZeekLogParser
from .real_time_detector import RealTimeDetector

__all__ = ['ZeekLogParser', 'RealTimeDetector']
