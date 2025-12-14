"""
Evaluation Module
=================

Provides metrics calculation and visualization tools for model evaluation.
"""

from .metrics import ModelEvaluator
from .visualizations import ResultVisualizer

__all__ = ['ModelEvaluator', 'ResultVisualizer']
