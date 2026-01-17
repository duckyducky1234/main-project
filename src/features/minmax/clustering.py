"""
Clustering-Based Imputation Layer.

Uses KMeans/MiniBatchKMeans clustering on clean data to group similar rows.
For each cluster:
- Store median/mean ratios of Min/Avg and Max/Avg
- Store cluster centroid for distance-based confidence

For imputation:
1. Assign row to nearest cluster
2. Apply cluster's ratio statistics to compute Min/Max
3. Confidence based on distance to centroid
"""

from typing import Dict, List, Optional, Any, Tuple
import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans, KMeans
from sklearn.preprocessing import StandardScaler

from src.utils.logging import get_logger
from .base import BaseLayerImputer, ImputationResult

logger = get_logger(__name__)


class ClusteringImputer(BaseLayerImputer):
    """
    Clustering-based imputation using KMeans.
    
    Clusters clean data based on Avg and other features.
    Each cluster has its own ratio statistics for imputation.
    
    Confidence is based on:
    - Distance to cluster centroid (closer = higher confidence)
    - Cluster sample size
    """
    
    layer_name = "clustering"
    
    def __init__(
        self,
        min_col: str,
        max_col: str,
        avg_col: str,
        feature_cols: Optional[List[str]] = None,
        n_clusters: int = 20,
        min_cluster_size: int = 30,
        random_state: int = 42,
        **kwargs,
    ):
        """
        Initialize clustering imputer.
        
        Args:
            feature_cols: Columns to use for clustering (default: just avg_col)
            n_clusters: Number of clusters
            min_cluster_size: Minimum samples per cluster for custom stats
        """
        super().__init__(
            min_col=min_col,
            max_col=max_col,
            avg_col=avg_col,
            random_state=random_state,
            **kwargs,
        )
        self.feature_cols = feature_cols or [avg_col]
        self.n_clusters = n_clusters
        self.min_cluster_size = min_cluster_size
        
        # Fitted attributes
        self.clusterer_: Optional[MiniBatchKMeans] = None
        self.scaler_: Optional[StandardScaler] = None
        self.cluster_stats_: Dict[int, Dict[str, float]] = {}
        self.global_stats_: Dict[str, float] = {}
        self.cluster_sizes_: Dict[int, int] = {}
        self.centroid_distances_: Dict[int, float] = {}  # Max distance in cluster
        self.feature_cols_used_: List[str] = []
    
    def _prepare_features(
        self, 
        df: pd.DataFrame, 
        fit: bool = False
    ) -> np.ndarray:
        """
        Prepare feature matrix for clustering.
        
        Args:
            df: Input DataFrame
            fit: Whether to fit the scaler
            
        Returns:
            Scaled feature matrix
        """
        # Use only available columns
        available_cols = [c for c in self.feature_cols if c in df.columns]
        if not available_cols:
            available_cols = [self.avg_col]
        
        if fit:
            self.feature_cols_used_ = available_cols
        else:
            available_cols = [c for c in self.feature_cols_used_ if c in df.columns]
        
        X = df[available_cols].fillna(0).values
        
        if fit:
            self.scaler_ = StandardScaler()
            X_scaled = self.scaler_.fit_transform(X)
        else:
            X_scaled = self.scaler_.transform(X) if self.scaler_ else X
        
        return X_scaled
    
    def fit(self, X: pd.DataFrame, y=None) -> "ClusteringImputer":
        """
        Fit clustering imputer on clean data.
        """
        clean_mask = self._create_clean_mask(X)
        clean_df = X[clean_mask].copy()
        
        n_clean = len(clean_df)
        logger.info(f"[Clustering] Fitting on {n_clean} clean rows with {self.n_clusters} clusters")
        
        # Prepare features
        X_features = self._prepare_features(clean_df, fit=True)
        
        # Adjust number of clusters if not enough data
        actual_n_clusters = min(self.n_clusters, n_clean // self.min_cluster_size)
        actual_n_clusters = max(actual_n_clusters, 2)
        
        # Fit clustering
        self.clusterer_ = MiniBatchKMeans(
            n_clusters=actual_n_clusters,
            random_state=self.random_state,
            batch_size=min(1024, n_clean),
            n_init=3,
        )
        cluster_labels = self.clusterer_.fit_predict(X_features)
        
        # Compute ratios
        avg_vals = clean_df[self.avg_col].values
        min_vals = clean_df[self.min_col].values
        max_vals = clean_df[self.max_col].values
        
        safe_avg = np.where(np.abs(avg_vals) < 1e-10, 1e-10, avg_vals)
        ratio_min = min_vals / safe_avg
        ratio_max = max_vals / safe_avg
        
        # Global stats
        self.global_stats_ = {
            'ratio_min_median': float(np.nanmedian(ratio_min)),
            'ratio_max_median': float(np.nanmedian(ratio_max)),
            'ratio_min_std': float(np.nanstd(ratio_min)),
            'ratio_max_std': float(np.nanstd(ratio_max)),
        }
        
        # Cluster-specific stats
        for cluster_id in range(actual_n_clusters):
            cluster_mask = cluster_labels == cluster_id
            n_cluster = cluster_mask.sum()
            self.cluster_sizes_[cluster_id] = int(n_cluster)
            
            if n_cluster < self.min_cluster_size:
                self.cluster_stats_[cluster_id] = self.global_stats_.copy()
            else:
                self.cluster_stats_[cluster_id] = {
                    'ratio_min_median': float(np.nanmedian(ratio_min[cluster_mask])),
                    'ratio_max_median': float(np.nanmedian(ratio_max[cluster_mask])),
                    'ratio_min_std': float(np.nanstd(ratio_min[cluster_mask])),
                    'ratio_max_std': float(np.nanstd(ratio_max[cluster_mask])),
                }
            
            # Compute max distance within cluster for confidence scaling
            if n_cluster > 0:
                cluster_features = X_features[cluster_mask]
                centroid = self.clusterer_.cluster_centers_[cluster_id]
                distances = np.linalg.norm(cluster_features - centroid, axis=1)
                self.centroid_distances_[cluster_id] = float(np.max(distances) + 1e-10)
        
        self.is_fitted_ = True
        logger.info(f"[Clustering] Fitted {actual_n_clusters} clusters")
        return self
    
    def predict(
        self, 
        X: pd.DataFrame, 
        invalid_mask: Optional[pd.Series] = None
    ) -> ImputationResult:
        """Generate predictions using cluster statistics."""
        if not self.is_fitted_:
            raise ValueError("Imputer not fitted")
        
        if invalid_mask is None:
            invalid_mask = pd.Series(True, index=X.index)
        
        X_pred = X[invalid_mask].copy()
        n_pred = len(X_pred)
        
        if n_pred == 0:
            return ImputationResult(
                min_pred=np.array([]),
                max_pred=np.array([]),
                confidence=np.array([]),
                method_name=self.layer_name,
            )
        
        # Prepare features and assign clusters
        X_features = self._prepare_features(X_pred, fit=False)
        cluster_labels = self.clusterer_.predict(X_features)
        
        # Compute distances to centroids
        distances = np.zeros(n_pred)
        for i in range(n_pred):
            centroid = self.clusterer_.cluster_centers_[cluster_labels[i]]
            distances[i] = np.linalg.norm(X_features[i] - centroid)
        
        avg_vals = X_pred[self.avg_col].values
        
        min_pred = np.zeros(n_pred)
        max_pred = np.zeros(n_pred)
        confidence = np.zeros(n_pred)
        
        for i in range(n_pred):
            cluster_id = int(cluster_labels[i])
            avg_val = avg_vals[i]
            
            # Get cluster stats (fallback to global)
            stats = self.cluster_stats_.get(cluster_id, self.global_stats_)
            
            # Compute predictions
            safe_avg = avg_val if abs(avg_val) > 1e-10 else 1e-10
            min_pred[i] = safe_avg * stats['ratio_min_median']
            max_pred[i] = safe_avg * stats['ratio_max_median']
            
            # Compute confidence based on distance
            max_dist = self.centroid_distances_.get(cluster_id, 1.0)
            dist_conf = np.exp(-distances[i] / max_dist)
            
            # Cluster size confidence
            cluster_size = self.cluster_sizes_.get(cluster_id, 0)
            size_conf = min(1.0, cluster_size / (self.min_cluster_size * 2))
            
            confidence[i] = 0.6 * dist_conf + 0.4 * size_conf
        
        return ImputationResult(
            min_pred=min_pred,
            max_pred=max_pred,
            confidence=confidence,
            method_name=self.layer_name,
            segment_ids=cluster_labels,
            metadata={
                'n_clusters': len(self.cluster_stats_),
                'feature_cols': self.feature_cols_used_,
            }
        )
