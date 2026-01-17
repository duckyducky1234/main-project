"""
Data I/O module.

Handles all data loading and saving operations:
- CSV, Parquet, Pickle formats
- YAML config loading
- Environment variable support for paths
"""

import os
from pathlib import Path
from typing import Union, Optional, Dict, Any

import pandas as pd
import yaml

from src.utils.logging import get_logger

logger = get_logger(__name__)


def load_yaml(path: Union[str, Path]) -> Dict[str, Any]:
    """
    Load YAML configuration file.
    
    Args:
        path: Path to YAML file
        
    Returns:
        Dictionary containing config
    """
    path = Path(path)
    
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    
    with open(path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    logger.debug(f"Loaded config from {path}")
    return config


def resolve_path(path: Union[str, Path]) -> Path:
    """
    Resolve path with environment variable support.
    
    Supports:
    - $INPUT_PATH, $OUTPUT_PATH for Docker
    - Regular paths
    
    Args:
        path: Path string (may contain env vars)
        
    Returns:
        Resolved Path object
    """
    path_str = str(path)
    
    # Replace environment variables
    for env_var in ['INPUT_PATH', 'OUTPUT_PATH', 'MODEL_PATH']:
        placeholder = f"${env_var}"
        if placeholder in path_str:
            env_value = os.environ.get(env_var, '')
            path_str = path_str.replace(placeholder, env_value)
    
    return Path(path_str)


def load_data(
    path: Union[str, Path],
    file_format: Optional[str] = None,
    **kwargs
) -> pd.DataFrame:
    """
    Load data from file.
    
    Args:
        path: Path to data file
        file_format: Force specific format ('csv', 'parquet', 'pickle')
                    Auto-detected from extension if None
        **kwargs: Additional arguments passed to pandas reader
        
    Returns:
        DataFrame with loaded data
    """
    path = resolve_path(path)
    
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {path}")
    
    # Auto-detect format from extension
    if file_format is None:
        suffix = path.suffix.lower()
        format_map = {
            '.csv': 'csv',
            '.parquet': 'parquet',
            '.pkl': 'pickle',
            '.pickle': 'pickle',
        }
        file_format = format_map.get(suffix, 'csv')
    
    # Load data
    loaders = {
        'csv': pd.read_csv,
        'parquet': pd.read_parquet,
        'pickle': pd.read_pickle,
    }
    
    loader = loaders.get(file_format)
    if loader is None:
        raise ValueError(f"Unsupported format: {file_format}")
    
    df = loader(path, **kwargs)
    
    logger.info(f"Loaded data from {path}: {df.shape[0]:,} rows × {df.shape[1]} columns")
    return df


def save_data(
    df: pd.DataFrame,
    path: Union[str, Path],
    file_format: Optional[str] = None,
    **kwargs
) -> None:
    """
    Save data to file.
    
    Args:
        df: DataFrame to save
        path: Output path
        file_format: Force specific format ('csv', 'parquet', 'pickle')
        **kwargs: Additional arguments passed to pandas writer
    """
    path = resolve_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    
    # Auto-detect format
    if file_format is None:
        suffix = path.suffix.lower()
        format_map = {
            '.csv': 'csv',
            '.parquet': 'parquet',
            '.pkl': 'pickle',
            '.pickle': 'pickle',
        }
        file_format = format_map.get(suffix, 'csv')
    
    # Save data
    if file_format == 'csv':
        kwargs.setdefault('index', False)
        df.to_csv(path, **kwargs)
    elif file_format == 'parquet':
        df.to_parquet(path, **kwargs)
    elif file_format == 'pickle':
        df.to_pickle(path, **kwargs)
    else:
        raise ValueError(f"Unsupported format: {file_format}")
    
    logger.info(f"Saved data to {path}: {df.shape[0]:,} rows × {df.shape[1]} columns")


def load_train_data(paths_config: str = "configs/paths.yaml") -> pd.DataFrame:
    """
    Load training data using paths config.
    
    Args:
        paths_config: Path to paths configuration file
        
    Returns:
        Training DataFrame
    """
    config = load_yaml(paths_config)
    train_path = config['data']['raw']['train']
    return load_data(train_path)


def load_test_data(paths_config: str = "configs/paths.yaml") -> pd.DataFrame:
    """
    Load test data using paths config.
    
    Args:
        paths_config: Path to paths configuration file
        
    Returns:
        Test DataFrame
    """
    config = load_yaml(paths_config)
    test_path = config['data']['raw']['test']
    return load_data(test_path)
