"""
Multi-Layer Min/Max Imputation System.

This module provides a comprehensive multi-method imputation framework
for fixing Min > Max violations in balance data.

Layers:
- Rule-based (RB): Segment-based quantile statistics
- Quantile Matching (QM): Empirical CDF matching
- Clustering (CL): KMeans/GMM-based imputation
- Regression (REG): Ridge/Huber regression

The system uses a meta-selector to choose the best method per row/segment
based on validation performance.
"""

from .base import BaseLayerImputer, ImputationResult
from .rule_based import RuleBasedImputer
from .quantile_matching import QuantileMatchingImputer
from .clustering import ClusteringImputer
from .regression import RegressionImputer
from .selector import MethodSelector
from .constraints import ConstraintEnforcer
from .pipeline import MultiLayerMinMaxImputer

__all__ = [
    'BaseLayerImputer',
    'ImputationResult',
    'RuleBasedImputer',
    'QuantileMatchingImputer',
    'ClusteringImputer',
    'RegressionImputer',
    'MethodSelector',
    'ConstraintEnforcer',
    'MultiLayerMinMaxImputer',
]
