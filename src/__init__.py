"""
Bank Predict - Transaction Amount Prediction
=============================================

A machine learning project for predicting average transaction amounts
for banking customers.

Modules:
--------
- data: Data loading, validation, and splitting
- features: Feature engineering and transformations
- models: Model training, tuning, and inference
- evaluation: Metrics, cross-validation, and reporting
- utils: Configuration, logging, and helper functions
"""

__version__ = "1.0.0"
__author__ = "Team"

from . import data
from . import features
from . import models
from . import evaluation
from . import utils
