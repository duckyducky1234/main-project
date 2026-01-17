"""
Data schema validation module.

Validates data structure, types, and required columns.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any
from pathlib import Path

import pandas as pd
import numpy as np

from src.utils.logging import get_logger
from src.data.io import load_yaml

logger = get_logger(__name__)


@dataclass
class DataSchema:
    """Schema definition for validation."""
    required_columns: List[str]
    dtypes: Dict[str, str]
    target: Optional[str] = None
    id_column: Optional[str] = None
    
    @classmethod
    def from_config(cls, config_path: str = "configs/dataset.yaml") -> "DataSchema":
        """Load schema from config file."""
        config = load_yaml(config_path)
        return cls(
            required_columns=config.get('required_columns', []),
            dtypes=config.get('dtypes', {}),
            target=config.get('target'),
            id_column=config.get('id_column'),
        )


def validate_schema(
    df: pd.DataFrame,
    schema: Optional[DataSchema] = None,
    config_path: str = "configs/dataset.yaml",
    strict: bool = False,
) -> Dict[str, Any]:
    """
    Validate DataFrame against schema.
    
    Args:
        df: DataFrame to validate
        schema: DataSchema instance (loaded from config if None)
        config_path: Path to dataset config
        strict: Raise exception on validation failure
        
    Returns:
        Dictionary with validation results
    """
    if schema is None:
        schema = DataSchema.from_config(config_path)
    
    results = {
        'valid': True,
        'errors': [],
        'warnings': [],
        'stats': {}
    }
    
    # Check required columns
    missing_columns = set(schema.required_columns) - set(df.columns)
    if missing_columns:
        results['errors'].append(f"Missing required columns: {missing_columns}")
        results['valid'] = False
    
    # Check data types
    for col, expected_dtype in schema.dtypes.items():
        if col not in df.columns:
            continue
            
        actual_dtype = str(df[col].dtype)
        
        # Flexible type checking
        type_compatible = False
        if expected_dtype == 'numeric':
            type_compatible = np.issubdtype(df[col].dtype, np.number)
        elif expected_dtype == 'string':
            type_compatible = df[col].dtype == 'object' or pd.api.types.is_string_dtype(df[col])
        elif expected_dtype == 'datetime':
            type_compatible = pd.api.types.is_datetime64_any_dtype(df[col])
        elif expected_dtype == 'int':
            type_compatible = np.issubdtype(df[col].dtype, np.integer)
        elif expected_dtype == 'float':
            type_compatible = np.issubdtype(df[col].dtype, np.floating)
        else:
            type_compatible = expected_dtype in actual_dtype
        
        if not type_compatible:
            results['warnings'].append(
                f"Column '{col}' type mismatch: expected {expected_dtype}, got {actual_dtype}"
            )
    
    # Validate target column
    if schema.target and schema.target in df.columns:
        target_col = df[schema.target]
        
        # Check for missing values in target
        missing_target = target_col.isna().sum()
        if missing_target > 0:
            results['errors'].append(
                f"Target column '{schema.target}' has {missing_target} missing values"
            )
            results['valid'] = False
        
        # Check for non-numeric target (for regression)
        if not np.issubdtype(target_col.dtype, np.number):
            results['errors'].append(
                f"Target column '{schema.target}' must be numeric for regression"
            )
            results['valid'] = False
    
    # Collect stats
    results['stats'] = {
        'n_rows': len(df),
        'n_columns': len(df.columns),
        'n_missing': df.isna().sum().sum(),
        'missing_pct': (df.isna().sum().sum() / df.size) * 100,
        'memory_mb': df.memory_usage(deep=True).sum() / 1024 / 1024,
    }
    
    # Log results
    if results['valid']:
        logger.info(f"Schema validation passed: {results['stats']['n_rows']:,} rows, {results['stats']['n_columns']} columns")
    else:
        logger.error(f"Schema validation failed: {results['errors']}")
    
    if results['warnings']:
        for warning in results['warnings']:
            logger.warning(warning)
    
    if strict and not results['valid']:
        raise ValueError(f"Schema validation failed: {results['errors']}")
    
    return results


def infer_schema(df: pd.DataFrame) -> DataSchema:
    """
    Infer schema from DataFrame.
    
    Args:
        df: DataFrame to infer schema from
        
    Returns:
        Inferred DataSchema
    """
    dtypes = {}
    for col in df.columns:
        dtype = df[col].dtype
        if np.issubdtype(dtype, np.integer):
            dtypes[col] = 'int'
        elif np.issubdtype(dtype, np.floating):
            dtypes[col] = 'float'
        elif pd.api.types.is_datetime64_any_dtype(dtype):
            dtypes[col] = 'datetime'
        else:
            dtypes[col] = 'string'
    
    return DataSchema(
        required_columns=list(df.columns),
        dtypes=dtypes,
    )
