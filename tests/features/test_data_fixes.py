"""
Tests for data fixes module.

Test cases for:
A) Min > Max imputation
B) Tenure fix
C) Zombie account detection
D) Staff binary normalization
E) Outlier flagging
"""

import pytest
import pandas as pd
import numpy as np

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.features.impute import MinMaxImputer, MultiMinMaxImputer
from src.features.data_fixes import (
    TenureFixer,
    ZombieAccountDetector,
    StaffNormalizer,
    OutlierFlagger,
    DataFixer,
)


# =============================================================================
# FIXTURES
# =============================================================================
@pytest.fixture
def sample_minmax_df():
    """Create sample DataFrame with Min > Max violations."""
    np.random.seed(42)
    n = 100
    
    # Clean data: Min < Max
    avg_vals = np.random.uniform(1000, 10000, n)
    min_vals = avg_vals * np.random.uniform(0.5, 0.9, n)
    max_vals = avg_vals * np.random.uniform(1.1, 1.5, n)
    
    # Inject violations (last 10 rows)
    min_vals[-10:] = avg_vals[-10:] * 1.5  # Min > Avg (wrong)
    max_vals[-10:] = avg_vals[-10:] * 0.5  # Max < Avg (wrong)
    
    return pd.DataFrame({
        'Customer_number': range(n),
        'Avg_Balance': avg_vals,
        'Min_Balance': min_vals,
        'Max_Balance': max_vals,
        'Age': np.random.uniform(25, 60, n),
        'Tenure': np.random.uniform(1, 20, n),
    })


@pytest.fixture
def sample_tenure_df():
    """Create sample DataFrame with tenure issues."""
    return pd.DataFrame({
        'Customer_number': range(10),
        'Age': [25, 30, 35, 22, 28, 40, 50, 23, 35, 45],
        # Tenure: some are in months (should divide by 12), some need clipping
        'Tenure': [
            5,      # OK: 5 < 25-18=7
            10,     # OK: 10 < 30-18=12
            15,     # OK: 15 < 35-18=17
            60,     # Months: 60/12=5, OK for age 22
            120,    # Months: 120/12=10, OK for age 28
            25,     # Too high: 25 > 40-18=22, need clip
            200,    # Months: 200/12=16.7, still > 50-18=32, OK after div
            100,    # Months: 100/12=8.3, still > 23-18=5, need clip
            20,     # Too high: 20 > 35-18=17, need clip
            30,     # Too high: 30 > 45-18=27, need clip
        ],
    })


@pytest.fixture
def sample_zombie_df():
    """Create sample DataFrame with zombie accounts."""
    return pd.DataFrame({
        'Customer_number': range(10),
        'No_CurrentAccount': [1, 0, 0, 2, 0, 1, 0, 0, 1, 0],
        'Avg_CurrentAccount_Balance': [
            1000,    # Normal
            5000,    # Zombie: No=0 but Balance!=0
            0,       # Not zombie: No=0 and Balance=0
            3000,    # Normal
            -200,    # Zombie: No=0 but Balance!=0 (negative)
            2000,    # Normal
            100,     # Zombie
            0,       # Not zombie
            500,     # Normal
            1500,    # Zombie
        ],
    })


@pytest.fixture
def sample_outlier_df():
    """Create sample DataFrame with outliers."""
    np.random.seed(42)
    n = 100
    
    # Normal distribution
    values = np.random.normal(1000, 100, n)
    
    # Inject extreme outliers
    values[-5:] = [5000, 6000, 7000, -3000, 8000]
    
    return pd.DataFrame({
        'Customer_number': range(n),
        'Amount': values,
    })


# =============================================================================
# TEST A: MIN > MAX IMPUTATION
# =============================================================================
class TestMinMaxImputation:
    """Tests for Min > Max imputation."""
    
    def test_identifies_violations(self, sample_minmax_df):
        """Test that violations are correctly identified."""
        imputer = MinMaxImputer(
            min_col='Min_Balance',
            max_col='Max_Balance',
            avg_col='Avg_Balance',
            name='test'
        )
        
        # Count violations before
        violations = (sample_minmax_df['Min_Balance'] > sample_minmax_df['Max_Balance']).sum()
        assert violations == 10, f"Expected 10 violations, got {violations}"
    
    def test_imputer_fixes_violations(self, sample_minmax_df):
        """Test that imputer fixes all violations."""
        imputer = MinMaxImputer(
            min_col='Min_Balance',
            max_col='Max_Balance',
            avg_col='Avg_Balance',
            name='test'
        )
        
        # Fit and transform
        result = imputer.fit_transform(sample_minmax_df)
        
        # Check no violations remain
        violations_after = (result['Min_Balance'] > result['Max_Balance']).sum()
        assert violations_after == 0, f"Expected 0 violations after fix, got {violations_after}"
    
    def test_imputer_preserves_clean_data(self, sample_minmax_df):
        """Test that clean data is not modified."""
        imputer = MinMaxImputer(
            min_col='Min_Balance',
            max_col='Max_Balance',
            avg_col='Avg_Balance',
            name='test'
        )
        
        # Get clean rows before
        clean_mask = sample_minmax_df['Min_Balance'] <= sample_minmax_df['Max_Balance']
        clean_min_before = sample_minmax_df.loc[clean_mask, 'Min_Balance'].values.copy()
        clean_max_before = sample_minmax_df.loc[clean_mask, 'Max_Balance'].values.copy()
        
        # Fit and transform
        result = imputer.fit_transform(sample_minmax_df)
        
        # Check clean rows are unchanged
        clean_min_after = result.loc[clean_mask, 'Min_Balance'].values
        clean_max_after = result.loc[clean_mask, 'Max_Balance'].values
        
        np.testing.assert_array_almost_equal(clean_min_before, clean_min_after)
        np.testing.assert_array_almost_equal(clean_max_before, clean_max_after)
    
    def test_imputed_values_valid(self, sample_minmax_df):
        """Test that imputed values satisfy Min <= Avg <= Max (or close)."""
        imputer = MinMaxImputer(
            min_col='Min_Balance',
            max_col='Max_Balance',
            avg_col='Avg_Balance',
            name='test'
        )
        
        result = imputer.fit_transform(sample_minmax_df)
        
        # Check Min <= Max for all rows
        assert (result['Min_Balance'] <= result['Max_Balance']).all()
        
        # Check Avg is roughly within [Min, Max] (allow some tolerance)
        # After imputation, we adjust Min/Max to include Avg
        assert (result['Min_Balance'] <= result['Avg_Balance']).all()
        assert (result['Avg_Balance'] <= result['Max_Balance']).all()


# =============================================================================
# TEST B: TENURE FIX
# =============================================================================
class TestTenureFix:
    """Tests for Tenure fix."""
    
    def test_identifies_issues(self, sample_tenure_df):
        """Test that tenure issues are identified."""
        max_tenure = sample_tenure_df['Age'] - 18
        issues = (sample_tenure_df['Tenure'] > max_tenure).sum()
        assert issues > 0, "Expected some tenure issues"
    
    def test_div12_fix(self, sample_tenure_df):
        """Test that div12 fix is applied correctly."""
        fixer = TenureFixer(age_col='Age', tenure_col='Tenure', min_banking_age=18)
        result = fixer.fit_transform(sample_tenure_df)
        
        # Check that Tenure_UnitFixed flag is set
        assert 'Tenure_UnitFixed' in result.columns
        assert result['Tenure_UnitFixed'].sum() > 0, "Expected some rows fixed by div12"
    
    def test_clip_fix(self, sample_tenure_df):
        """Test that clip fix is applied when div12 doesn't work."""
        fixer = TenureFixer(age_col='Age', tenure_col='Tenure', min_banking_age=18)
        result = fixer.fit_transform(sample_tenure_df)
        
        # Check that Tenure_Clipped flag is set
        assert 'Tenure_Clipped' in result.columns
    
    def test_all_tenure_valid_after_fix(self, sample_tenure_df):
        """Test that all tenure values are valid after fix."""
        fixer = TenureFixer(age_col='Age', tenure_col='Tenure', min_banking_age=18)
        result = fixer.fit_transform(sample_tenure_df)
        
        # Check Tenure <= Age - 18 for all rows
        max_tenure = result['Age'] - 18
        assert (result['Tenure'] <= max_tenure).all(), "All tenure should be <= Age - 18 after fix"
    
    def test_fix_type_column(self, sample_tenure_df):
        """Test that Tenure_FixType column is created."""
        fixer = TenureFixer(age_col='Age', tenure_col='Tenure', min_banking_age=18)
        result = fixer.fit_transform(sample_tenure_df)
        
        assert 'Tenure_FixType' in result.columns
        assert set(result['Tenure_FixType'].unique()).issubset({'none', 'div12', 'clip', 'clip_negative'})


# =============================================================================
# TEST C: ZOMBIE ACCOUNT
# =============================================================================
class TestZombieAccount:
    """Tests for zombie account detection."""
    
    def test_detects_zombies(self, sample_zombie_df):
        """Test that zombie accounts are detected."""
        detector = ZombieAccountDetector(
            pairs=[{
                'no_col': 'No_CurrentAccount',
                'balance_col': 'Avg_CurrentAccount_Balance',
                'name': 'CurrentAccount'
            }]
        )
        
        result = detector.fit_transform(sample_zombie_df)
        
        # Check zombie flag column exists
        assert 'Is_Zombie_CurrentAccount' in result.columns
        
        # Count zombies (No=0 and Balance!=0)
        expected_zombies = (
            (sample_zombie_df['No_CurrentAccount'] == 0) & 
            (sample_zombie_df['Avg_CurrentAccount_Balance'] != 0)
        ).sum()
        actual_zombies = result['Is_Zombie_CurrentAccount'].sum()
        
        assert actual_zombies == expected_zombies, f"Expected {expected_zombies}, got {actual_zombies}"
    
    def test_zombie_balance_abs(self, sample_zombie_df):
        """Test that Zombie_Balance_Abs is created correctly."""
        detector = ZombieAccountDetector(
            pairs=[{
                'no_col': 'No_CurrentAccount',
                'balance_col': 'Avg_CurrentAccount_Balance',
                'name': 'CurrentAccount'
            }]
        )
        
        result = detector.fit_transform(sample_zombie_df)
        
        assert 'Zombie_Balance_Abs_CurrentAccount' in result.columns
        
        # Zombie balance should be abs value for zombies, 0 otherwise
        zombies = result['Is_Zombie_CurrentAccount'] == 1
        non_zombies = result['Is_Zombie_CurrentAccount'] == 0
        
        # All non-zombie should have 0
        assert (result.loc[non_zombies, 'Zombie_Balance_Abs_CurrentAccount'] == 0).all()
        
        # Zombie should have positive values
        assert (result.loc[zombies, 'Zombie_Balance_Abs_CurrentAccount'] >= 0).all()


# =============================================================================
# TEST D: STAFF BINARY
# =============================================================================
class TestStaffBinary:
    """Tests for staff binary normalization."""
    
    def test_binary_stays_binary(self):
        """Test that already binary values stay unchanged."""
        df = pd.DataFrame({
            'Staff': [0, 1, 0, 1, 0, 0, 1, 0]
        })
        
        normalizer = StaffNormalizer(col='Staff')
        result = normalizer.fit_transform(df)
        
        # Original values should be preserved
        np.testing.assert_array_equal(df['Staff'].values, result['Staff'].values)
    
    def test_normalizes_non_binary(self):
        """Test that non-binary values are normalized."""
        df = pd.DataFrame({
            'Staff': [0, 1, 2, 3, 0, 1, 5, 0]
        })
        
        normalizer = StaffNormalizer(col='Staff')
        result = normalizer.fit_transform(df)
        
        # All non-zero should become 1
        expected = [0, 1, 1, 1, 0, 1, 1, 0]
        np.testing.assert_array_equal(result['Staff'].values, expected)
    
    def test_is_staff_column(self):
        """Test that Is_Staff column is created."""
        df = pd.DataFrame({
            'Staff': [0, 1, 0, 1]
        })
        
        normalizer = StaffNormalizer(col='Staff')
        result = normalizer.fit_transform(df)
        
        assert 'Is_Staff' in result.columns


# =============================================================================
# TEST E: OUTLIER FLAGS
# =============================================================================
class TestOutlierFlags:
    """Tests for outlier flagging."""
    
    def test_detects_outliers(self, sample_outlier_df):
        """Test that outliers are detected."""
        flagger = OutlierFlagger(
            cols=['Amount'],
            method='iqr',
            threshold=3.0
        )
        
        result = flagger.fit_transform(sample_outlier_df)
        
        # Check outlier flag columns exist
        assert 'Is_Outlier_Amount' in result.columns
        assert 'Is_High_Value' in result.columns
        
        # Should detect the injected outliers
        n_outliers = result['Is_Outlier_Amount'].sum()
        assert n_outliers >= 5, f"Expected at least 5 outliers, got {n_outliers}"
    
    def test_high_value_flag(self, sample_outlier_df):
        """Test that Is_High_Value flag is set correctly."""
        flagger = OutlierFlagger(
            cols=['Amount'],
            method='iqr',
            threshold=3.0
        )
        
        result = flagger.fit_transform(sample_outlier_df)
        
        # High value should be 1 for positive outliers
        high_values = result.loc[result['Is_High_Value'] == 1, 'Amount']
        
        # Most high values should be above the median
        median = sample_outlier_df['Amount'].median()
        assert (high_values > median).mean() > 0.5
    
    def test_bounds_calculation(self, sample_outlier_df):
        """Test that bounds are calculated correctly."""
        flagger = OutlierFlagger(
            cols=['Amount'],
            method='iqr',
            threshold=3.0
        )
        
        flagger.fit(sample_outlier_df)
        stats = flagger.get_stats()
        
        # Bounds should exist
        assert 'Amount' in stats['bounds']
        lower, upper = stats['bounds']['Amount']
        
        # Bounds should be reasonable
        assert lower < sample_outlier_df['Amount'].median()
        assert upper > sample_outlier_df['Amount'].median()


# =============================================================================
# INTEGRATION TEST
# =============================================================================
class TestDataFixerIntegration:
    """Integration tests for combined DataFixer."""
    
    def test_full_pipeline(self):
        """Test full data fix pipeline."""
        # Create sample data with all types of issues
        np.random.seed(42)
        n = 50
        
        df = pd.DataFrame({
            'Customer_number': range(n),
            'Age': np.random.uniform(25, 55, n),
            'Tenure': np.random.uniform(1, 30, n),  # Some will exceed Age-18
            'Staff': np.random.choice([0, 1], n),
            'No_CurrentAccount': np.random.choice([0, 1, 2], n),
            'Avg_CurrentAccount_Balance': np.random.uniform(-1000, 10000, n),
            'Min_CurrentAccount_Balance': np.random.uniform(-500, 5000, n),
            'Max_CurrentAccount_Balance': np.random.uniform(0, 15000, n),
            'Avg_Trans_Amount': np.random.uniform(1000, 100000, n),
        })
        
        # Inject some Min > Max violations
        df.loc[df.index[:5], 'Min_CurrentAccount_Balance'] = df.loc[df.index[:5], 'Max_CurrentAccount_Balance'] + 1000
        
        config = {
            'enabled': True,
            'min_max_imputation': {
                'enabled': True,
                'pairs': [{
                    'min_col': 'Min_CurrentAccount_Balance',
                    'max_col': 'Max_CurrentAccount_Balance',
                    'avg_col': 'Avg_CurrentAccount_Balance',
                    'name': 'CurrentAccount'
                }],
                'imputer_model': 'ridge'
            },
            'tenure_fix': {
                'enabled': True,
                'age_col': 'Age',
                'tenure_col': 'Tenure',
                'min_banking_age': 18
            },
            'zombie_account': {
                'enabled': True,
                'pairs': [{
                    'no_col': 'No_CurrentAccount',
                    'balance_col': 'Avg_CurrentAccount_Balance',
                    'name': 'CurrentAccount'
                }]
            },
            'staff_fix': {
                'enabled': True,
                'col': 'Staff'
            },
            'outlier_flags': {
                'enabled': True,
                'method': 'iqr',
                'threshold': 3.0,
                'cols': ['Avg_Trans_Amount', 'Avg_CurrentAccount_Balance']
            }
        }
        
        fixer = DataFixer(config)
        result = fixer.fit_transform(df)
        
        # Check all fixes were applied
        # A) No Min > Max violations
        assert (result['Min_CurrentAccount_Balance'] <= result['Max_CurrentAccount_Balance']).all()
        
        # B) Tenure columns exist
        assert 'Tenure_FixType' in result.columns
        
        # C) Zombie columns exist
        assert 'Is_Zombie_CurrentAccount' in result.columns
        
        # D) Staff is binary
        assert 'Is_Staff' in result.columns
        
        # E) Outlier flags exist
        assert 'Is_High_Value' in result.columns


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
