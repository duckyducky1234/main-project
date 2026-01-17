"""
MinMax Imputation Report Generator.

Generates comprehensive reports on multi-layer MinMax imputation results:
- Summary statistics
- Method performance metrics
- Segment-level breakdown
- Distribution shift analysis
- Before/after examples
"""

from typing import Dict, List, Optional, Any
from datetime import datetime
from pathlib import Path
import json

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

from src.utils.logging import get_logger

logger = get_logger(__name__)


class MinMaxImputationReporter:
    """
    Generates detailed reports for MinMax imputation runs.
    """
    
    def __init__(self, output_dir: str = "reports/qc/minmax_imputation"):
        """
        Initialize reporter.
        
        Args:
            output_dir: Base directory for reports
        """
        self.output_dir = Path(output_dir)
        self.run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.run_dir = self.output_dir / self.run_id
    
    def generate_full_report(
        self,
        imputers: Dict[str, Any],
        df_before: pd.DataFrame,
        df_after: pd.DataFrame,
        column_pairs: List[Dict[str, str]],
    ) -> str:
        """
        Generate full report for all imputers.
        
        Args:
            imputers: Dict of name -> MultiLayerMinMaxImputer
            df_before: DataFrame before imputation
            df_after: DataFrame after imputation
            column_pairs: List of {min_col, max_col, avg_col, name}
            
        Returns:
            Path to report directory
        """
        self.run_dir.mkdir(parents=True, exist_ok=True)
        
        # 1. Summary report
        summary = self._generate_summary(imputers, df_before, df_after, column_pairs)
        self._write_summary_md(summary)
        
        # 2. Method metrics CSV
        method_metrics = self._collect_method_metrics(imputers)
        self._write_method_metrics_csv(method_metrics)
        
        # 3. Segment metrics CSV
        segment_metrics = self._collect_segment_metrics(imputers)
        self._write_segment_metrics_csv(segment_metrics)
        
        # 4. Distribution shift analysis
        dist_shift = self._compute_distribution_shift(df_before, df_after, column_pairs)
        self._write_distribution_shift_csv(dist_shift)
        
        # 5. Before/after examples
        examples = self._collect_examples(df_before, df_after, column_pairs)
        self._write_examples_csv(examples)
        
        # 6. JSON metadata
        self._write_metadata_json(imputers, summary)
        
        logger.info(f"Reports generated in {self.run_dir}")
        return str(self.run_dir)
    
    def _generate_summary(
        self,
        imputers: Dict[str, Any],
        df_before: pd.DataFrame,
        df_after: pd.DataFrame,
        column_pairs: List[Dict[str, str]],
    ) -> Dict[str, Any]:
        """Generate summary statistics."""
        summary = {
            'run_id': self.run_id,
            'timestamp': datetime.now().isoformat(),
            'total_rows': len(df_before),
            'column_pairs': [],
        }
        
        total_violations_before = 0
        total_violations_after = 0
        total_imputed = 0
        
        for pair in column_pairs:
            name = pair.get('name', pair['min_col'])
            min_col = pair['min_col']
            max_col = pair['max_col']
            
            # Count violations
            violations_before = (df_before[min_col] > df_before[max_col]).sum()
            violations_after = (df_after[min_col] > df_after[max_col]).sum()
            
            # Get imputer stats
            imputer = imputers.get(name)
            imputer_stats = imputer.get_stats() if imputer else {}
            
            pair_summary = {
                'name': name,
                'min_col': min_col,
                'max_col': max_col,
                'violations_before': int(violations_before),
                'violations_after': int(violations_after),
                'n_imputed': imputer_stats.get('n_imputed', 0),
                'method_counts': imputer_stats.get('method_counts', {}),
                'avg_confidence': imputer_stats.get('avg_confidence', 0),
                'constraint_fixes': imputer_stats.get('constraint_fixes', {}),
            }
            
            summary['column_pairs'].append(pair_summary)
            total_violations_before += violations_before
            total_violations_after += violations_after
            total_imputed += imputer_stats.get('n_imputed', 0)
        
        summary['total_violations_before'] = total_violations_before
        summary['total_violations_after'] = total_violations_after
        summary['total_imputed'] = total_imputed
        summary['all_violations_fixed'] = total_violations_after == 0
        
        return summary
    
    def _write_summary_md(self, summary: Dict[str, Any]) -> None:
        """Write summary as Markdown."""
        lines = [
            "# MinMax Imputation Report",
            "",
            f"**Run ID:** {summary['run_id']}",
            f"**Timestamp:** {summary['timestamp']}",
            f"**Total Rows:** {summary['total_rows']:,}",
            "",
            "## Overall Summary",
            "",
            f"- Violations Before: {summary['total_violations_before']:,}",
            f"- Violations After: {summary['total_violations_after']:,}",
            f"- Total Imputed: {summary['total_imputed']:,}",
            f"- All Violations Fixed: {'YES' if summary['all_violations_fixed'] else 'NO'}",
            "",
            "## Per-Column Breakdown",
            "",
        ]
        
        for pair in summary['column_pairs']:
            lines.extend([
                f"### {pair['name']}",
                "",
                f"- Min Column: `{pair['min_col']}`",
                f"- Max Column: `{pair['max_col']}`",
                f"- Violations Before: {pair['violations_before']:,}",
                f"- Violations After: {pair['violations_after']:,}",
                f"- Rows Imputed: {pair['n_imputed']:,}",
                f"- Avg Confidence: {pair['avg_confidence']:.3f}",
                "",
                "**Method Breakdown:**",
                "",
            ])
            
            for method, count in pair.get('method_counts', {}).items():
                lines.append(f"- {method}: {count:,}")
            
            lines.append("")
            
            if pair.get('constraint_fixes'):
                lines.append("**Constraint Fixes:**")
                lines.append("")
                for fix_type, count in pair['constraint_fixes'].items():
                    if isinstance(count, (int, float)) and count > 0:
                        lines.append(f"- {fix_type}: {count:,}")
                lines.append("")
        
        with open(self.run_dir / "01_summary.md", 'w', encoding='utf-8') as f:
            f.write('\n'.join(lines))
    
    def _collect_method_metrics(self, imputers: Dict[str, Any]) -> List[Dict]:
        """Collect method metrics from all imputers."""
        metrics = []
        
        for name, imputer in imputers.items():
            if not hasattr(imputer, 'selector_') or imputer.selector_ is None:
                continue
            
            eval_summary = imputer.selector_.get_evaluation_summary()
            
            for method_name, method_eval in eval_summary.get('method_evaluations', {}).items():
                metrics.append({
                    'imputer': name,
                    'method': method_name,
                    'overall_mae_min': method_eval.get('overall_mae_min', 0),
                    'overall_mae_max': method_eval.get('overall_mae_max', 0),
                    'overall_combined_mae': method_eval.get('overall_combined_mae', 0),
                    'avg_confidence': method_eval.get('avg_confidence', 0),
                    'n_segments_evaluated': method_eval.get('n_segments_evaluated', 0),
                })
        
        return metrics
    
    def _write_method_metrics_csv(self, metrics: List[Dict]) -> None:
        """Write method metrics to CSV."""
        if metrics:
            df = pd.DataFrame(metrics)
            df.to_csv(self.run_dir / "02_method_metrics.csv", index=False)
    
    def _collect_segment_metrics(self, imputers: Dict[str, Any]) -> List[Dict]:
        """Collect segment-level metrics."""
        metrics = []
        
        for name, imputer in imputers.items():
            if not hasattr(imputer, 'selector_') or imputer.selector_ is None:
                continue
            
            segment_best = imputer.selector_.segment_best_method_
            
            for seg_id, best_method in segment_best.items():
                metrics.append({
                    'imputer': name,
                    'segment_id': seg_id,
                    'best_method': best_method,
                })
        
        return metrics
    
    def _write_segment_metrics_csv(self, metrics: List[Dict]) -> None:
        """Write segment metrics to CSV."""
        if metrics:
            df = pd.DataFrame(metrics)
            df.to_csv(self.run_dir / "03_segment_metrics.csv", index=False)
    
    def _compute_distribution_shift(
        self,
        df_before: pd.DataFrame,
        df_after: pd.DataFrame,
        column_pairs: List[Dict[str, str]],
    ) -> List[Dict]:
        """Compute distribution shift statistics."""
        results = []
        
        for pair in column_pairs:
            name = pair.get('name', pair['min_col'])
            min_col = pair['min_col']
            max_col = pair['max_col']
            avg_col = pair['avg_col']
            
            # Identify imputed rows
            imputed_mask = df_before[min_col] > df_before[max_col]
            
            if imputed_mask.sum() == 0:
                continue
            
            # Clean rows for comparison
            clean_mask = ~imputed_mask
            
            # Compute ratios
            def safe_ratio(vals, avg):
                safe_avg = np.where(np.abs(avg) < 1e-10, 1e-10, avg)
                return vals / safe_avg
            
            # Before imputation (clean data only)
            clean_min_ratio = safe_ratio(
                df_before.loc[clean_mask, min_col].values,
                df_before.loc[clean_mask, avg_col].values
            )
            clean_max_ratio = safe_ratio(
                df_before.loc[clean_mask, max_col].values,
                df_before.loc[clean_mask, avg_col].values
            )
            
            # After imputation (imputed rows)
            imputed_min_ratio = safe_ratio(
                df_after.loc[imputed_mask, min_col].values,
                df_after.loc[imputed_mask, avg_col].values
            )
            imputed_max_ratio = safe_ratio(
                df_after.loc[imputed_mask, max_col].values,
                df_after.loc[imputed_mask, avg_col].values
            )
            
            # Filter valid values
            clean_min_ratio = clean_min_ratio[np.isfinite(clean_min_ratio)]
            clean_max_ratio = clean_max_ratio[np.isfinite(clean_max_ratio)]
            imputed_min_ratio = imputed_min_ratio[np.isfinite(imputed_min_ratio)]
            imputed_max_ratio = imputed_max_ratio[np.isfinite(imputed_max_ratio)]
            
            result = {
                'name': name,
                'n_clean': len(clean_min_ratio),
                'n_imputed': len(imputed_min_ratio),
            }
            
            # KS tests
            if len(clean_min_ratio) > 0 and len(imputed_min_ratio) > 0:
                try:
                    ks_min, p_min = scipy_stats.ks_2samp(clean_min_ratio, imputed_min_ratio)
                    result['ks_min_ratio'] = ks_min
                    result['p_min_ratio'] = p_min
                except Exception:
                    pass
                
                try:
                    ks_max, p_max = scipy_stats.ks_2samp(clean_max_ratio, imputed_max_ratio)
                    result['ks_max_ratio'] = ks_max
                    result['p_max_ratio'] = p_max
                except Exception:
                    pass
            
            # Quantile comparison
            for q in [10, 50, 90]:
                if len(clean_min_ratio) > 0 and len(imputed_min_ratio) > 0:
                    result[f'clean_min_ratio_p{q}'] = np.percentile(clean_min_ratio, q)
                    result[f'imputed_min_ratio_p{q}'] = np.percentile(imputed_min_ratio, q)
                if len(clean_max_ratio) > 0 and len(imputed_max_ratio) > 0:
                    result[f'clean_max_ratio_p{q}'] = np.percentile(clean_max_ratio, q)
                    result[f'imputed_max_ratio_p{q}'] = np.percentile(imputed_max_ratio, q)
            
            results.append(result)
        
        return results
    
    def _write_distribution_shift_csv(self, results: List[Dict]) -> None:
        """Write distribution shift to CSV."""
        if results:
            df = pd.DataFrame(results)
            df.to_csv(self.run_dir / "04_distribution_shift.csv", index=False)
    
    def _collect_examples(
        self,
        df_before: pd.DataFrame,
        df_after: pd.DataFrame,
        column_pairs: List[Dict[str, str]],
        n_examples: int = 50,
    ) -> pd.DataFrame:
        """Collect before/after examples."""
        examples = []
        
        for pair in column_pairs:
            name = pair.get('name', pair['min_col'])
            min_col = pair['min_col']
            max_col = pair['max_col']
            avg_col = pair['avg_col']
            
            # Identify imputed rows
            imputed_mask = df_before[min_col] > df_before[max_col]
            imputed_idx = df_before[imputed_mask].index
            
            if len(imputed_idx) == 0:
                continue
            
            # Sample
            n_sample = min(n_examples // len(column_pairs), len(imputed_idx))
            sample_idx = np.random.choice(imputed_idx, n_sample, replace=False)
            
            for idx in sample_idx:
                examples.append({
                    'column_pair': name,
                    'index': idx,
                    'avg': df_before.loc[idx, avg_col],
                    'min_before': df_before.loc[idx, min_col],
                    'max_before': df_before.loc[idx, max_col],
                    'min_after': df_after.loc[idx, min_col],
                    'max_after': df_after.loc[idx, max_col],
                    'violation_before': 'YES' if df_before.loc[idx, min_col] > df_before.loc[idx, max_col] else 'NO',
                    'violation_after': 'YES' if df_after.loc[idx, min_col] > df_after.loc[idx, max_col] else 'NO',
                })
        
        return pd.DataFrame(examples)
    
    def _write_examples_csv(self, examples: pd.DataFrame) -> None:
        """Write examples to CSV."""
        if len(examples) > 0:
            examples.to_csv(self.run_dir / "05_examples_before_after.csv", index=False)
    
    def _write_metadata_json(self, imputers: Dict[str, Any], summary: Dict) -> None:
        """Write metadata JSON."""
        metadata = {
            'run_id': self.run_id,
            'timestamp': datetime.now().isoformat(),
            'summary': summary,
            'imputer_configs': {},
        }
        
        for name, imputer in imputers.items():
            if hasattr(imputer, 'fit_stats_'):
                metadata['imputer_configs'][name] = imputer.fit_stats_
        
        with open(self.run_dir / "metadata.json", 'w') as f:
            json.dump(metadata, f, indent=2, default=str)


def generate_report(
    imputers: Dict[str, Any],
    df_before: pd.DataFrame,
    df_after: pd.DataFrame,
    column_pairs: List[Dict[str, str]],
    output_dir: str = "reports/qc/minmax_imputation",
) -> str:
    """
    Convenience function to generate full report.
    
    Returns path to report directory.
    """
    reporter = MinMaxImputationReporter(output_dir)
    return reporter.generate_full_report(imputers, df_before, df_after, column_pairs)
