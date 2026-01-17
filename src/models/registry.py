"""
Model registry module.

Tracks and manages model versions and artifacts.
"""

from typing import Dict, List, Optional, Any
from pathlib import Path
from datetime import datetime
import json
import shutil

from src.utils.logging import get_logger

logger = get_logger(__name__)


class ModelRegistry:
    """
    Simple file-based model registry.
    """
    
    def __init__(self, registry_dir: str = "models"):
        """
        Initialize registry.
        
        Args:
            registry_dir: Directory to store models
        """
        self.registry_dir = Path(registry_dir)
        self.registry_dir.mkdir(parents=True, exist_ok=True)
        
        self._metadata_file = self.registry_dir / "registry.json"
        self._metadata = self._load_metadata()
    
    def _load_metadata(self) -> Dict[str, Any]:
        """Load registry metadata."""
        if self._metadata_file.exists():
            with open(self._metadata_file, 'r') as f:
                return json.load(f)
        return {'models': {}, 'production': None}
    
    def _save_metadata(self) -> None:
        """Save registry metadata."""
        with open(self._metadata_file, 'w') as f:
            json.dump(self._metadata, f, indent=2, default=str)
    
    def register(
        self,
        model_path: str,
        name: str,
        version: Optional[str] = None,
        metrics: Optional[Dict[str, float]] = None,
        tags: Optional[List[str]] = None,
        description: Optional[str] = None,
    ) -> str:
        """
        Register a model in the registry.
        
        Args:
            model_path: Path to model file
            name: Model name
            version: Version string (auto-generated if None)
            metrics: Model metrics
            tags: Model tags
            description: Model description
            
        Returns:
            Model ID
        """
        source_path = Path(model_path)
        if not source_path.exists():
            raise FileNotFoundError(f"Model file not found: {model_path}")
        
        # Generate version
        if version is None:
            existing = [
                m['version'] for m in self._metadata['models'].values()
                if m['name'] == name
            ]
            version_num = len(existing) + 1
            version = f"v{version_num}"
        
        # Create model ID
        model_id = f"{name}_{version}"
        
        # Copy model to registry
        dest_dir = self.registry_dir / model_id
        dest_dir.mkdir(parents=True, exist_ok=True)
        
        dest_path = dest_dir / source_path.name
        shutil.copy2(source_path, dest_path)
        
        # Copy metadata if exists
        meta_path = source_path.with_suffix('.json')
        if meta_path.exists():
            shutil.copy2(meta_path, dest_dir / meta_path.name)
        
        # Register in metadata
        self._metadata['models'][model_id] = {
            'name': name,
            'version': version,
            'path': str(dest_path),
            'metrics': metrics or {},
            'tags': tags or [],
            'description': description,
            'registered_at': datetime.now().isoformat(),
        }
        
        self._save_metadata()
        
        logger.info(f"Registered model: {model_id}")
        return model_id
    
    def get(self, model_id: str) -> Dict[str, Any]:
        """
        Get model metadata.
        
        Args:
            model_id: Model ID
            
        Returns:
            Model metadata
        """
        if model_id not in self._metadata['models']:
            raise KeyError(f"Model not found: {model_id}")
        
        return self._metadata['models'][model_id]
    
    def get_path(self, model_id: str) -> str:
        """
        Get model file path.
        
        Args:
            model_id: Model ID
            
        Returns:
            Path to model file
        """
        model_info = self.get(model_id)
        return model_info['path']
    
    def list_models(self, name: Optional[str] = None) -> List[Dict[str, Any]]:
        """
        List registered models.
        
        Args:
            name: Filter by model name
            
        Returns:
            List of model metadata
        """
        models = list(self._metadata['models'].values())
        
        if name:
            models = [m for m in models if m['name'] == name]
        
        return sorted(models, key=lambda x: x.get('registered_at', ''), reverse=True)
    
    def promote_to_production(self, model_id: str) -> None:
        """
        Promote model to production.
        
        Args:
            model_id: Model ID to promote
        """
        if model_id not in self._metadata['models']:
            raise KeyError(f"Model not found: {model_id}")
        
        self._metadata['production'] = model_id
        self._save_metadata()
        
        logger.info(f"Promoted to production: {model_id}")
    
    def get_production_model(self) -> Optional[Dict[str, Any]]:
        """
        Get production model metadata.
        
        Returns:
            Production model metadata or None
        """
        prod_id = self._metadata.get('production')
        if prod_id and prod_id in self._metadata['models']:
            return self._metadata['models'][prod_id]
        return None
    
    def get_production_path(self) -> Optional[str]:
        """
        Get production model path.
        
        Returns:
            Path to production model or None
        """
        model = self.get_production_model()
        return model['path'] if model else None
    
    def delete(self, model_id: str) -> None:
        """
        Delete a registered model.
        
        Args:
            model_id: Model ID to delete
        """
        if model_id not in self._metadata['models']:
            raise KeyError(f"Model not found: {model_id}")
        
        # Remove files
        model_dir = self.registry_dir / model_id
        if model_dir.exists():
            shutil.rmtree(model_dir)
        
        # Remove from metadata
        del self._metadata['models'][model_id]
        
        # Clear production if deleted
        if self._metadata.get('production') == model_id:
            self._metadata['production'] = None
        
        self._save_metadata()
        
        logger.info(f"Deleted model: {model_id}")
    
    def compare_models(self, model_ids: List[str]) -> Dict[str, Any]:
        """
        Compare multiple models.
        
        Args:
            model_ids: List of model IDs to compare
            
        Returns:
            Comparison results
        """
        comparison = {'models': []}
        
        for model_id in model_ids:
            if model_id in self._metadata['models']:
                comparison['models'].append({
                    'id': model_id,
                    **self._metadata['models'][model_id]
                })
        
        # Find best model by metrics
        if comparison['models']:
            metrics_to_compare = ['rmse', 'mae', 'r2']
            for metric in metrics_to_compare:
                values = [
                    (m['id'], m['metrics'].get(metric))
                    for m in comparison['models']
                    if m['metrics'].get(metric) is not None
                ]
                if values:
                    if metric == 'r2':
                        best = max(values, key=lambda x: x[1])
                    else:
                        best = min(values, key=lambda x: x[1])
                    comparison[f'best_{metric}'] = best[0]
        
        return comparison
