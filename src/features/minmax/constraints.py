"""
Business Constraints Enforcement Module.

Applies hard constraints to ensure imputed values are valid:
1. Min <= Max (always enforced)
2. Min <= Avg <= Max (optional, business-dependent)
3. Non-negative constraint (optional, for certain balance types)
4. Upper bound limits (optional, configurable)

All constraint violations are logged and tracked.
"""

from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, field
import numpy as np
import pandas as pd

from src.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class ConstraintResult:
    """Result of constraint enforcement."""
    min_values: np.ndarray
    max_values: np.ndarray
    n_min_le_max_fixed: int = 0
    n_min_le_avg_fixed: int = 0
    n_avg_le_max_fixed: int = 0
    n_clipped_negative_min: int = 0
    n_clipped_negative_max: int = 0
    n_clipped_upper_bound: int = 0
    total_fixes: int = 0
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'n_min_le_max_fixed': self.n_min_le_max_fixed,
            'n_min_le_avg_fixed': self.n_min_le_avg_fixed,
            'n_avg_le_max_fixed': self.n_avg_le_max_fixed,
            'n_clipped_negative_min': self.n_clipped_negative_min,
            'n_clipped_negative_max': self.n_clipped_negative_max,
            'n_clipped_upper_bound': self.n_clipped_upper_bound,
            'total_fixes': self.total_fixes,
        }


class ConstraintEnforcer:
    """
    Enforces business constraints on imputed Min/Max values.
    
    Constraints (in order of application):
    1. Non-negative: Clip Min and Max to >= 0 (if enabled)
    2. Upper bound: Clip Max to <= limit (if configured)
    3. Min <= Max: Swap if violated
    4. Min <= Avg <= Max: Adjust Min/Max to include Avg (if enabled)
    """
    
    def __init__(
        self,
        enforce_min_le_max: bool = True,
        enforce_min_le_avg_le_max: bool = False,
        enforce_non_negative: bool = False,
        max_upper_bound: Optional[float] = None,
        min_lower_bound: Optional[float] = None,
    ):
        """
        Initialize constraint enforcer.
        
        Args:
            enforce_min_le_max: Always ensure Min <= Max
            enforce_min_le_avg_le_max: Ensure Min <= Avg <= Max
            enforce_non_negative: Clip values to >= 0
            max_upper_bound: Maximum allowed value for Max
            min_lower_bound: Minimum allowed value for Min
        """
        self.enforce_min_le_max = enforce_min_le_max
        self.enforce_min_le_avg_le_max = enforce_min_le_avg_le_max
        self.enforce_non_negative = enforce_non_negative
        self.max_upper_bound = max_upper_bound
        self.min_lower_bound = min_lower_bound
    
    def enforce(
        self,
        min_values: np.ndarray,
        max_values: np.ndarray,
        avg_values: Optional[np.ndarray] = None,
    ) -> ConstraintResult:
        """
        Apply all constraints to Min/Max values.
        
        Args:
            min_values: Imputed Min values
            max_values: Imputed Max values
            avg_values: Original Avg values (for Min <= Avg <= Max constraint)
            
        Returns:
            ConstraintResult with fixed values and statistics
        """
        min_out = min_values.copy()
        max_out = max_values.copy()
        
        n_total = len(min_values)
        result = ConstraintResult(
            min_values=min_out,
            max_values=max_out,
        )
        
        # 1. Non-negative constraint
        if self.enforce_non_negative:
            neg_min = min_out < 0
            neg_max = max_out < 0
            
            result.n_clipped_negative_min = int(neg_min.sum())
            result.n_clipped_negative_max = int(neg_max.sum())
            
            min_out = np.maximum(min_out, 0)
            max_out = np.maximum(max_out, 0)
        
        # 2. Lower bound constraint
        if self.min_lower_bound is not None:
            min_out = np.maximum(min_out, self.min_lower_bound)
        
        # 3. Upper bound constraint
        if self.max_upper_bound is not None:
            over_limit = max_out > self.max_upper_bound
            result.n_clipped_upper_bound = int(over_limit.sum())
            max_out = np.minimum(max_out, self.max_upper_bound)
        
        # 4. Min <= Max constraint
        if self.enforce_min_le_max:
            violation = min_out > max_out
            result.n_min_le_max_fixed = int(violation.sum())
            
            if violation.any():
                # Swap values where violated
                temp_min = np.where(violation, max_out, min_out)
                temp_max = np.where(violation, min_out, max_out)
                min_out, max_out = temp_min, temp_max
        
        # 5. Min <= Avg <= Max constraint
        if self.enforce_min_le_avg_le_max and avg_values is not None:
            # Ensure Min <= Avg
            min_over_avg = min_out > avg_values
            result.n_min_le_avg_fixed = int(min_over_avg.sum())
            min_out = np.where(min_over_avg, avg_values, min_out)
            
            # Ensure Avg <= Max
            avg_over_max = avg_values > max_out
            result.n_avg_le_max_fixed = int(avg_over_max.sum())
            max_out = np.where(avg_over_max, avg_values, max_out)
        
        result.min_values = min_out
        result.max_values = max_out
        result.total_fixes = (
            result.n_min_le_max_fixed +
            result.n_min_le_avg_fixed +
            result.n_avg_le_max_fixed +
            result.n_clipped_negative_min +
            result.n_clipped_negative_max +
            result.n_clipped_upper_bound
        )
        
        if result.total_fixes > 0:
            logger.info(f"[Constraints] Applied {result.total_fixes} fixes")
            if result.n_min_le_max_fixed > 0:
                logger.info(f"  - Min <= Max swaps: {result.n_min_le_max_fixed}")
            if result.n_min_le_avg_fixed > 0:
                logger.info(f"  - Min <= Avg adjustments: {result.n_min_le_avg_fixed}")
            if result.n_avg_le_max_fixed > 0:
                logger.info(f"  - Avg <= Max adjustments: {result.n_avg_le_max_fixed}")
            if result.n_clipped_negative_min > 0:
                logger.info(f"  - Negative Min clipped: {result.n_clipped_negative_min}")
            if result.n_clipped_negative_max > 0:
                logger.info(f"  - Negative Max clipped: {result.n_clipped_negative_max}")
        
        return result
    
    def validate(
        self,
        min_values: np.ndarray,
        max_values: np.ndarray,
        avg_values: Optional[np.ndarray] = None,
    ) -> Dict[str, int]:
        """
        Validate values without modifying them.
        
        Returns count of constraint violations.
        """
        violations = {
            'min_gt_max': int((min_values > max_values).sum()),
            'negative_min': 0,
            'negative_max': 0,
            'min_gt_avg': 0,
            'avg_gt_max': 0,
            'over_upper_bound': 0,
        }
        
        if self.enforce_non_negative:
            violations['negative_min'] = int((min_values < 0).sum())
            violations['negative_max'] = int((max_values < 0).sum())
        
        if avg_values is not None and self.enforce_min_le_avg_le_max:
            violations['min_gt_avg'] = int((min_values > avg_values).sum())
            violations['avg_gt_max'] = int((avg_values > max_values).sum())
        
        if self.max_upper_bound is not None:
            violations['over_upper_bound'] = int((max_values > self.max_upper_bound).sum())
        
        violations['total'] = sum(violations.values())
        return violations


def create_enforcer_from_config(config: Dict[str, Any]) -> ConstraintEnforcer:
    """
    Create ConstraintEnforcer from config dict.
    
    Expected config structure:
    {
        'enforce_min_le_max': True,
        'enforce_min_le_avg_le_max': False,
        'non_negative': False,
        'max_upper_bound': null,
    }
    """
    return ConstraintEnforcer(
        enforce_min_le_max=config.get('enforce_min_le_max', True),
        enforce_min_le_avg_le_max=config.get('enforce_min_le_avg_le_max', False),
        enforce_non_negative=config.get('non_negative', False),
        max_upper_bound=config.get('max_upper_bound'),
        min_lower_bound=config.get('min_lower_bound'),
    )
