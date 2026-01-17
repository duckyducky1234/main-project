"""
Tests for data loading and I/O operations.
"""

import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import tempfile
import os

import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.data.io import load_data, save_data, load_yaml, resolve_path


class TestLoadData:
    """Tests for load_data function."""
    
    def test_load_csv(self, tmp_path):
        """Test loading CSV file."""
        # Create test CSV
        df = pd.DataFrame({'a': [1, 2, 3], 'b': [4, 5, 6]})
        csv_path = tmp_path / "test.csv"
        df.to_csv(csv_path, index=False)
        
        # Load and verify
        loaded = load_data(csv_path)
        assert len(loaded) == 3
        assert list(loaded.columns) == ['a', 'b']
    
    def test_load_parquet(self, tmp_path):
        """Test loading Parquet file."""
        df = pd.DataFrame({'a': [1, 2, 3], 'b': [4, 5, 6]})
        parquet_path = tmp_path / "test.parquet"
        df.to_parquet(parquet_path)
        
        loaded = load_data(parquet_path)
        assert len(loaded) == 3
    
    def test_load_nonexistent_file(self):
        """Test loading non-existent file raises error."""
        with pytest.raises(FileNotFoundError):
            load_data("nonexistent_file.csv")


class TestSaveData:
    """Tests for save_data function."""
    
    def test_save_csv(self, tmp_path):
        """Test saving CSV file."""
        df = pd.DataFrame({'a': [1, 2, 3], 'b': [4, 5, 6]})
        csv_path = tmp_path / "output.csv"
        
        save_data(df, csv_path)
        
        assert csv_path.exists()
        loaded = pd.read_csv(csv_path)
        assert len(loaded) == 3
    
    def test_save_creates_directory(self, tmp_path):
        """Test that save_data creates parent directories."""
        df = pd.DataFrame({'a': [1, 2, 3]})
        nested_path = tmp_path / "nested" / "dir" / "output.csv"
        
        save_data(df, nested_path)
        
        assert nested_path.exists()


class TestResolvePath:
    """Tests for resolve_path function."""
    
    def test_resolve_regular_path(self):
        """Test resolving regular path."""
        path = resolve_path("data/train.csv")
        assert str(path) == "data/train.csv"
    
    def test_resolve_env_var(self, monkeypatch):
        """Test resolving path with environment variable."""
        monkeypatch.setenv("INPUT_PATH", "/data/input")
        
        path = resolve_path("$INPUT_PATH/test.csv")
        assert str(path) == "/data/input/test.csv"


class TestLoadYaml:
    """Tests for load_yaml function."""
    
    def test_load_yaml(self, tmp_path):
        """Test loading YAML file."""
        yaml_path = tmp_path / "config.yaml"
        yaml_path.write_text("key: value\nnested:\n  a: 1\n  b: 2")
        
        config = load_yaml(yaml_path)
        
        assert config['key'] == 'value'
        assert config['nested']['a'] == 1
    
    def test_load_nonexistent_yaml(self):
        """Test loading non-existent YAML raises error."""
        with pytest.raises(FileNotFoundError):
            load_yaml("nonexistent.yaml")
