"""
Seed management for reproducibility.
"""

import os
import random
from typing import Optional

import numpy as np


def set_seed(seed: int = 42) -> None:
    """
    Set random seed for reproducibility across all libraries.
    
    Args:
        seed: Random seed value
    """
    random.seed(seed)
    np.random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    
    # Try to set seeds for optional libraries
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass
    
    try:
        import tensorflow as tf
        tf.random.set_seed(seed)
    except ImportError:
        pass


def get_seed_from_config(config_path: str = "configs/model.yaml") -> int:
    """
    Get seed from config file.
    
    Args:
        config_path: Path to model config
        
    Returns:
        Seed value
    """
    import yaml
    from pathlib import Path
    
    path = Path(config_path)
    if path.exists():
        with open(path, 'r') as f:
            config = yaml.safe_load(f)
            return config.get('seed', 42)
    return 42
