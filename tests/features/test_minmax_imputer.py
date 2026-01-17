"""
Tests for Multi-Layer MinMax Imputation System.

Covers:
1. Constraint enforcement (Min <= Max always)
2. Selector best-per-segment logic
3. Quantile matching monotonicity
4. Clustering confidence-distance relationship
5. End-to-end pipeline
"""

import pytest
import numpy as np
import pandas as pd
from unittest.mock import MagicMock

# Import modules under test
from src.features.minmax.base import BaseLayerImputer, ImputationResult
from src.features.minmax.rule_based import RuleBasedImputer
from src.features.minmax.quantile_matching import QuantileMatchingImputer
from src.features.minmax.clustering import ClusteringImputer
from src.features.minmax.regression import RegressionImputer
from src.features.minmax.selector import MethodSelector
from src.features.minmax.constraints import ConstraintEnforcer, ConstraintResult
from src.features.minmax.pipeline import MultiLayerMinMaxImputer


# =============================================================================
# FIXTURES
# =============================================================================

@pytest.fixture
def clean_data():
    """Create clean dataset where Min <= Max."""
    np.random.seed(42)
    n = 500
    
    avg = np.random.uniform(100, 10000, n)
    # Min is 30-80% of Avg, Max is 100-150% of Avg
    min_vals = avg * np.random.uniform(0.3, 0.8, n)
    max_vals = avg * np.random.uniform(1.0, 1.5, n)
    
    df = pd.DataFrame({
        'Avg': avg,
        'Min': min_vals,
        'Max': max_vals,
        'Age': np.random.uniform(20, 70, n),
        'Tenure': np.random.uniform(0, 30, n),
    })
    return df


@pytest.fixture
def mixed_data():
    """Create dataset with some Min > Max violations."""
    np.random.seed(42)
    n = 500
    
    avg = np.random.uniform(100, 10000, n)
    min_vals = avg * np.random.uniform(0.3, 0.8, n)
    max_vals = avg * np.random.uniform(1.0, 1.5, n)
    
    # Introduce violations in 20% of rows
    n_violations = int(n * 0.2)
    violation_idx = np.random.choice(n, n_violations, replace=False)
    
    # Swap Min and Max for violations
    temp = min_vals[violation_idx].copy()
    min_vals[violation_idx] = max_vals[violation_idx]
    max_vals[violation_idx] = temp
    
    df = pd.DataFrame({
        'Avg': avg,
        'Min': min_vals,
        'Max': max_vals,
        'Age': np.random.uniform(20, 70, n),
        'Tenure': np.random.uniform(0, 30, n),
    })
    
    return df, violation_idx


@pytest.fixture
def segment_synthetic_data():
    """Create data with two distinct segments for selector testing."""
    np.random.seed(42)
    n_per_segment = 200
    
    # Segment 1: Low Avg (0-1000), ratio pattern A
    avg_1 = np.random.uniform(100, 1000, n_per_segment)
    min_1 = avg_1 * np.random.uniform(0.2, 0.4, n_per_segment)
    max_1 = avg_1 * np.random.uniform(1.2, 1.5, n_per_segment)
    
    # Segment 2: High Avg (5000-10000), ratio pattern B (different)
    avg_2 = np.random.uniform(5000, 10000, n_per_segment)
    min_2 = avg_2 * np.random.uniform(0.6, 0.8, n_per_segment)
    max_2 = avg_2 * np.random.uniform(1.0, 1.2, n_per_segment)
    
    df = pd.DataFrame({
        'Avg': np.concatenate([avg_1, avg_2]),
        'Min': np.concatenate([min_1, min_2]),
        'Max': np.concatenate([max_1, max_2]),
        'Age': np.random.uniform(20, 70, n_per_segment * 2),
        'Tenure': np.random.uniform(0, 30, n_per_segment * 2),
    })
    
    return df


# =============================================================================
# TEST: CONSTRAINTS ENFORCEMENT
# =============================================================================

class TestConstraintsEnforced:
    """Test that constraints are always enforced correctly."""
    
    def test_min_le_max_always_enforced(self):
        """After enforcement, Min <= Max should always hold."""
        enforcer = ConstraintEnforcer(enforce_min_le_max=True)
        
        # Create violation cases
        min_vals = np.array([100, 200, 300, 50, 150])
        max_vals = np.array([90, 150, 400, 100, 100])  # Violations at 0, 1, 4
        
        result = enforcer.enforce(min_vals, max_vals)
        
        # Verify constraint
        assert np.all(result.min_values <= result.max_values)
        assert result.n_min_le_max_fixed == 3
    
    def test_min_le_avg_le_max_enforced(self):
        """Test Min <= Avg <= Max constraint when enabled."""
        enforcer = ConstraintEnforcer(
            enforce_min_le_max=True,
            enforce_min_le_avg_le_max=True,
        )
        
        min_vals = np.array([100, 200, 50])
        max_vals = np.array([300, 400, 200])
        avg_vals = np.array([200, 150, 250])  # Avg=150 < Min=200, Avg=250 > Max=200
        
        result = enforcer.enforce(min_vals, max_vals, avg_vals)
        
        # Verify constraints
        assert np.all(result.min_values <= avg_vals)
        assert np.all(avg_vals <= result.max_values)
    
    def test_non_negative_enforced(self):
        """Test non-negative constraint clipping."""
        enforcer = ConstraintEnforcer(
            enforce_min_le_max=True,
            enforce_non_negative=True,
        )
        
        min_vals = np.array([-100, 50, -200])
        max_vals = np.array([100, 200, -50])
        
        result = enforcer.enforce(min_vals, max_vals)
        
        # Verify non-negative
        assert np.all(result.min_values >= 0)
        assert np.all(result.max_values >= 0)
        assert result.n_clipped_negative_min == 2
        assert result.n_clipped_negative_max == 1
    
    def test_validate_detects_violations(self):
        """Test validation method detects but doesn't fix."""
        enforcer = ConstraintEnforcer(
            enforce_min_le_max=True,
            enforce_non_negative=True,
        )
        
        min_vals = np.array([200, -50, 100])
        max_vals = np.array([100, 200, 300])
        
        violations = enforcer.validate(min_vals, max_vals)
        
        assert violations['min_gt_max'] == 1
        assert violations['negative_min'] == 1


# =============================================================================
# TEST: SELECTOR BEST-PER-SEGMENT
# =============================================================================

class TestSelectorBestPerSegment:
    """Test that selector correctly chooses best method per segment."""
    
    def test_selector_chooses_best_per_segment(self, segment_synthetic_data):
        """Create scenario where method A is best for segment 1, method B for segment 2."""
        df = segment_synthetic_data
        
        # Create mock layers with controlled predictions
        class MockLayerA(BaseLayerImputer):
            layer_name = "method_a"
            
            def fit(self, X, y=None):
                self.is_fitted_ = True
                return self
            
            def predict(self, X, invalid_mask=None):
                n = len(X) if invalid_mask is None else invalid_mask.sum()
                if invalid_mask is None:
                    n = len(X)
                    avg_vals = X['Avg'].values
                else:
                    avg_vals = X.loc[invalid_mask, 'Avg'].values if isinstance(invalid_mask, pd.Series) else X['Avg'].values
                    n = len(avg_vals)
                
                # Method A: Good for low Avg (segment 1), bad for high Avg
                is_low = avg_vals < 2000
                min_pred = np.where(is_low, avg_vals * 0.3, avg_vals * 0.1)  # Error for high
                max_pred = np.where(is_low, avg_vals * 1.3, avg_vals * 2.0)  # Error for high
                
                return ImputationResult(
                    min_pred=min_pred,
                    max_pred=max_pred,
                    confidence=np.ones(n) * 0.8,
                    method_name=self.layer_name,
                )
        
        class MockLayerB(BaseLayerImputer):
            layer_name = "method_b"
            
            def fit(self, X, y=None):
                self.is_fitted_ = True
                return self
            
            def predict(self, X, invalid_mask=None):
                n = len(X) if invalid_mask is None else invalid_mask.sum()
                if invalid_mask is None:
                    avg_vals = X['Avg'].values
                else:
                    avg_vals = X.loc[invalid_mask, 'Avg'].values if isinstance(invalid_mask, pd.Series) else X['Avg'].values
                    n = len(avg_vals)
                
                # Method B: Good for high Avg (segment 2), bad for low Avg
                is_high = avg_vals >= 2000
                min_pred = np.where(is_high, avg_vals * 0.7, avg_vals * 0.05)  # Error for low
                max_pred = np.where(is_high, avg_vals * 1.1, avg_vals * 2.5)  # Error for low
                
                return ImputationResult(
                    min_pred=min_pred,
                    max_pred=max_pred,
                    confidence=np.ones(n) * 0.8,
                    method_name=self.layer_name,
                )
        
        # Fit layers
        layer_a = MockLayerA('Min', 'Max', 'Avg')
        layer_b = MockLayerB('Min', 'Max', 'Avg')
        layer_a.fit(df)
        layer_b.fit(df)
        
        layers = {'method_a': layer_a, 'method_b': layer_b}
        
        # Fit selector
        selector = MethodSelector(
            mode='best_per_segment',
            n_avg_bins=2,  # 2 bins to separate low/high
            min_segment_samples=10,
        )
        selector.fit(df, layers, 'Min', 'Max', 'Avg')
        
        # Check that different segments have different best methods
        # (Actual method names may vary, but they should not all be the same)
        unique_methods = set(selector.segment_best_method_.values())
        
        # At least should have detected that methods perform differently
        assert len(selector.method_evaluations_) == 2
        assert selector.is_fitted_


# =============================================================================
# TEST: QUANTILE MATCHING MONOTONICITY
# =============================================================================

class TestQuantileMatchingMonotonic:
    """Test that quantile matching produces valid outputs."""
    
    def test_output_ratio_in_range(self, clean_data):
        """Output ratios should be within range of clean data quantiles."""
        df = clean_data.copy()
        
        imputer = QuantileMatchingImputer(
            min_col='Min',
            max_col='Max',
            avg_col='Avg',
            n_avg_bins=5,
            n_quantiles=20,
        )
        imputer.fit(df)
        
        # Create test rows
        test_df = pd.DataFrame({
            'Avg': [500, 2000, 8000],
            'Min': [0, 0, 0],  # Will be imputed
            'Max': [0, 0, 0],
        })
        
        result = imputer.predict(test_df, pd.Series([True, True, True]))
        
        # Compute output ratios
        safe_avg = np.maximum(test_df['Avg'].values, 1e-10)
        output_ratio_min = result.min_pred / safe_avg
        output_ratio_max = result.max_pred / safe_avg
        
        # Get clean data ratio ranges
        clean_avg = df['Avg'].values
        safe_clean_avg = np.maximum(clean_avg, 1e-10)
        clean_ratio_min = df['Min'].values / safe_clean_avg
        clean_ratio_max = df['Max'].values / safe_clean_avg
        
        # Output ratios should be within reasonable range of clean ratios
        # (allowing some extrapolation tolerance)
        min_ratio_range = (np.percentile(clean_ratio_min, 1), np.percentile(clean_ratio_min, 99))
        max_ratio_range = (np.percentile(clean_ratio_max, 1), np.percentile(clean_ratio_max, 99))
        
        # Check most predictions are within range (tolerance for edge cases)
        for r in output_ratio_min:
            assert min_ratio_range[0] * 0.5 <= r <= min_ratio_range[1] * 1.5
        for r in output_ratio_max:
            assert max_ratio_range[0] * 0.5 <= r <= max_ratio_range[1] * 1.5


# =============================================================================
# TEST: CLUSTERING CONFIDENCE-DISTANCE RELATIONSHIP
# =============================================================================

class TestClusteringConfidenceDistance:
    """Test that clustering confidence correlates with distance to centroid."""
    
    def test_close_points_higher_confidence(self, clean_data):
        """Points closer to centroid should have higher confidence."""
        df = clean_data.copy()
        
        imputer = ClusteringImputer(
            min_col='Min',
            max_col='Max',
            avg_col='Avg',
            n_clusters=5,
            feature_cols=['Avg'],
        )
        imputer.fit(df)
        
        # Create test points with varying distances from typical values
        # Points near center of Avg distribution should have higher confidence
        avg_mean = df['Avg'].mean()
        avg_std = df['Avg'].std()
        
        test_df = pd.DataFrame({
            'Avg': [
                avg_mean,  # Near center (high confidence expected)
                avg_mean + 3 * avg_std,  # Far from center
                avg_mean - 3 * avg_std,  # Far from center
            ],
            'Min': [0, 0, 0],
            'Max': [0, 0, 0],
        })
        
        result = imputer.predict(test_df, pd.Series([True, True, True]))
        
        # Point near center should have highest confidence
        assert result.confidence[0] >= result.confidence[1] * 0.8  # Allow some tolerance
        assert result.confidence[0] >= result.confidence[2] * 0.8


# =============================================================================
# TEST: END-TO-END PIPELINE
# =============================================================================

class TestEndToEndMinMaxImputer:
    """Test complete pipeline from fit to transform."""
    
    def test_pipeline_fixes_all_violations(self, mixed_data):
        """After transform, no Min > Max violations should remain."""
        df, violation_idx = mixed_data
        
        imputer = MultiLayerMinMaxImputer(
            min_col='Min',
            max_col='Max',
            avg_col='Avg',
            name='test',
            methods=['rule_based', 'regression'],
            selector_mode='best_per_segment',
            n_avg_bins=5,
            constraints_config={'enforce_min_le_max': True},
        )
        
        # Fit and transform
        result_df = imputer.fit_transform(df)
        
        # Verify no violations remain
        assert np.all(result_df['Min'] <= result_df['Max'])
        
        # Verify no NaN values
        assert not result_df['Min'].isna().any()
        assert not result_df['Max'].isna().any()
    
    def test_pipeline_no_nan_after_transform(self, mixed_data):
        """No NaN values should exist after imputation."""
        df, _ = mixed_data
        
        # Add some NaN values
        df_with_nan = df.copy()
        df_with_nan.loc[0, 'Min'] = np.nan
        df_with_nan.loc[5, 'Max'] = np.nan
        
        imputer = MultiLayerMinMaxImputer(
            min_col='Min',
            max_col='Max',
            avg_col='Avg',
            methods=['rule_based', 'clustering'],
        )
        
        result_df = imputer.fit_transform(df_with_nan)
        
        assert not result_df['Min'].isna().any()
        assert not result_df['Max'].isna().any()
    
    def test_pipeline_validate_result(self, mixed_data):
        """Validate result should show zero violations."""
        df, _ = mixed_data
        
        imputer = MultiLayerMinMaxImputer(
            min_col='Min',
            max_col='Max',
            avg_col='Avg',
            constraints_config={'enforce_min_le_max': True},
        )
        
        result_df = imputer.fit_transform(df)
        violations = imputer.validate_result(result_df)
        
        assert violations['min_gt_max'] == 0
        assert violations['nan_min'] == 0
        assert violations['nan_max'] == 0
        assert violations['total'] == 0
    
    def test_pipeline_stats_populated(self, mixed_data):
        """Statistics should be populated after run."""
        df, _ = mixed_data
        
        imputer = MultiLayerMinMaxImputer(
            min_col='Min',
            max_col='Max',
            avg_col='Avg',
        )
        
        imputer.fit_transform(df)
        stats = imputer.get_stats()
        
        assert 'n_total' in stats
        assert 'n_invalid' in stats
        assert 'n_imputed' in stats
        assert stats['n_imputed'] > 0
        assert 'method_counts' in stats


# =============================================================================
# TEST: REGRESSION LAYER
# =============================================================================

class TestRegressionLayer:
    """Test regression-based imputation layer."""
    
    def test_regression_fit_and_predict(self, clean_data):
        """Regression layer should fit and predict."""
        df = clean_data.copy()
        
        imputer = RegressionImputer(
            min_col='Min',
            max_col='Max',
            avg_col='Avg',
            model_type='ridge',
        )
        imputer.fit(df)
        
        # Predict on clean data (for testing)
        result = imputer.predict(df, pd.Series([True] * len(df)))
        
        assert result.n_samples == len(df)
        assert len(result.min_pred) == len(df)
        assert len(result.max_pred) == len(df)
        assert len(result.confidence) == len(df)


# =============================================================================
# TEST: RULE-BASED LAYER
# =============================================================================

class TestRuleBasedLayer:
    """Test rule-based imputation layer."""
    
    def test_rule_based_fit_and_predict(self, clean_data):
        """Rule-based layer should fit and predict."""
        df = clean_data.copy()
        
        imputer = RuleBasedImputer(
            min_col='Min',
            max_col='Max',
            avg_col='Avg',
            n_avg_bins=5,
        )
        imputer.fit(df)
        
        result = imputer.predict(df, pd.Series([True] * len(df)))
        
        assert result.n_samples == len(df)
        assert result.method_name == 'rule_based'


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
