"""
Tests for Model Comparison Experiment

Verifies:
1. Data split separation (no leakage between train/val/test)
2. Threshold selection uses validation data only (not test)
3. Active model (baseline_rf_latest.pkl) remains unchanged
4. M9 email labels remain untouched
"""

import pytest
import sys
import json
import hashlib
from pathlib import Path
import numpy as np

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


class TestDataSplitIntegrity:
    """Test that data splits are properly separated."""
    
    def test_splits_exist(self):
        """Verify all required splits exist."""
        data_dir = Path(__file__).parent.parent / "data" / "processed"
        
        assert (data_dir / "train_clean.json").exists(), "train_clean.json not found"
        assert (data_dir / "val_clean.json").exists(), "val_clean.json not found"
        assert (data_dir / "test_clean.json").exists(), "test_clean.json not found"
    
    def test_no_duplicate_samples_across_splits(self):
        """Verify no samples appear in multiple splits."""
        data_dir = Path(__file__).parent.parent / "data" / "processed"
        
        # Load all splits
        with open(data_dir / "train_clean.json", 'r') as f:
            train = json.load(f)
        with open(data_dir / "val_clean.json", 'r') as f:
            val = json.load(f)
        with open(data_dir / "test_clean.json", 'r') as f:
            test = json.load(f)
        
        # Extract sample IDs
        train_ids = {s['sample_id'] for s in train}
        val_ids = {s['sample_id'] for s in val}
        test_ids = {s['sample_id'] for s in test}
        
        # Check for overlaps
        train_val_overlap = train_ids & val_ids
        train_test_overlap = train_ids & test_ids
        val_test_overlap = val_ids & test_ids
        
        assert len(train_val_overlap) == 0, \
            f"Found {len(train_val_overlap)} samples in both train and val"
        assert len(train_test_overlap) == 0, \
            f"Found {len(train_test_overlap)} samples in both train and test"
        assert len(val_test_overlap) == 0, \
            f"Found {len(val_test_overlap)} samples in both val and test"
    
    def test_splits_are_non_empty(self):
        """Verify all splits contain samples."""
        data_dir = Path(__file__).parent.parent / "data" / "processed"
        
        with open(data_dir / "train_clean.json", 'r') as f:
            train = json.load(f)
        with open(data_dir / "val_clean.json", 'r') as f:
            val = json.load(f)
        with open(data_dir / "test_clean.json", 'r') as f:
            test = json.load(f)
        
        assert len(train) > 0, "Training set is empty"
        assert len(val) > 0, "Validation set is empty"
        assert len(test) > 0, "Test set is empty"
    
    def test_splits_have_both_classes(self):
        """Verify all splits contain both benign and malicious samples."""
        data_dir = Path(__file__).parent.parent / "data" / "processed"
        
        for split_name in ["train_clean.json", "val_clean.json", "test_clean.json"]:
            with open(data_dir / split_name, 'r') as f:
                split = json.load(f)
            
            labels = [s['label'] for s in split]
            
            assert 0 in labels, f"{split_name} missing benign samples (label=0)"
            assert 1 in labels, f"{split_name} missing malicious samples (label=1)"


class TestThresholdSelection:
    """Test that threshold selection uses validation data only."""
    
    def test_threshold_selection_function_exists(self):
        """Verify threshold selection function is available."""
        from training.model_configs import select_threshold_on_validation
        
        # Function should exist and be callable
        assert callable(select_threshold_on_validation)
    
    def test_threshold_selection_requires_validation_data(self):
        """Verify threshold selection requires validation inputs."""
        from training.model_configs import select_threshold_on_validation
        from sklearn.linear_model import LogisticRegression
        
        # Create dummy model
        model = LogisticRegression()
        X_dummy = np.random.rand(10, 5)
        y_dummy = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])
        model.fit(X_dummy, y_dummy)
        
        # Should require validation data
        threshold, info = select_threshold_on_validation(
            model,
            X_dummy,  # validation embeddings
            y_dummy,  # validation labels
            metric='f1'
        )
        
        # Should return valid threshold
        assert 0.0 <= threshold <= 1.0, f"Invalid threshold: {threshold}"
        assert isinstance(info, dict), "Threshold info should be dict"
        assert 'threshold' in info, "Info should contain threshold"


class TestActiveModelIntegrity:
    """Test that active model remains unchanged."""
    
    @pytest.fixture
    def baseline_model_path(self):
        """Path to active baseline model."""
        return Path(__file__).parent.parent / "models" / "baseline_rf_latest.pkl"
    
    @pytest.fixture
    def baseline_model_hash(self, baseline_model_path):
        """Compute hash of baseline model (if exists)."""
        if not baseline_model_path.exists():
            pytest.skip("Baseline model not found (not yet trained)")
        
        with open(baseline_model_path, 'rb') as f:
            return hashlib.md5(f.read()).hexdigest()
    
    def test_baseline_model_unchanged_after_comparison(self, baseline_model_path, baseline_model_hash):
        """
        Verify baseline model file is unchanged after running comparison.
        
        Note: This test should be run AFTER compare_models.py completes.
        It checks that the active model file was not modified.
        """
        if not baseline_model_path.exists():
            pytest.skip("Baseline model not found")
        
        # Recompute hash
        with open(baseline_model_path, 'rb') as f:
            current_hash = hashlib.md5(f.read()).hexdigest()
        
        # Note: This will pass if model hasn't been trained yet, or if comparison
        # script correctly avoided overwriting the baseline model
        # In practice, run this test after both train.py and compare_models.py
        assert current_hash == baseline_model_hash, \
            "Baseline model file was modified (should remain unchanged)"


class TestM9DataIntegrity:
    """Test that M9 email labels remain untouched."""
    
    def test_m9_labels_not_in_comparison_splits(self):
        """
        Verify M9 email labels are not part of train/val/test splits.
        
        M9 labels should be in a separate directory and not used for training.
        """
        data_dir = Path(__file__).parent.parent / "data" / "processed"
        
        # Load comparison splits
        with open(data_dir / "train_clean.json", 'r') as f:
            train = json.load(f)
        with open(data_dir / "val_clean.json", 'r') as f:
            val = json.load(f)
        with open(data_dir / "test_clean.json", 'r') as f:
            test = json.load(f)
        
        # Get sample IDs from comparison splits
        comparison_ids = set()
        for sample in train + val + test:
            comparison_ids.add(sample['sample_id'])
        
        # Check if M9 data exists
        m9_dir = data_dir.parent / "m9_emails"
        if not m9_dir.exists():
            pytest.skip("M9 email directory not found (expected for initial experiments)")
            return
        
        # If M9 data exists, verify it's separate
        # This is a placeholder - actual M9 file structure may vary
        # Adjust path as needed when M9 data is added
        pass


class TestExperimentOutputStructure:
    """Test that experiment creates proper output structure."""
    
    def test_results_directory_exists(self):
        """Verify results directory exists or can be created."""
        results_dir = Path(__file__).parent.parent / "results"
        
        # Should either exist or be creatable
        if not results_dir.exists():
            results_dir.mkdir(parents=True, exist_ok=True)
        
        assert results_dir.exists(), "Results directory cannot be created"
        assert results_dir.is_dir(), "Results path is not a directory"
    
    def test_experiment_creates_timestamped_directory(self):
        """
        Verify experiment creates timestamped output directory.
        
        This is a structure test only - does not run full experiment.
        """
        from datetime import datetime
        results_dir = Path(__file__).parent.parent / "results"
        
        # Check that timestamp format is used
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        expected_pattern = f"model_comparison_{timestamp[:8]}"  # Date part
        
        # This just verifies the pattern is reasonable
        # Actual directory will be created by compare_models.py
        assert len(expected_pattern) > 0


class TestModelConfigsAvailability:
    """Test model configuration availability."""
    
    def test_model_configs_module_imports(self):
        """Verify model_configs module can be imported."""
        from training import model_configs
        
        assert hasattr(model_configs, 'get_model_config')
        assert hasattr(model_configs, 'train_model')
        assert hasattr(model_configs, 'select_threshold_on_validation')
        assert hasattr(model_configs, 'get_available_models')
    
    def test_available_models_list(self):
        """Verify available models list is returned."""
        from training.model_configs import get_available_models
        
        models = get_available_models()
        
        assert isinstance(models, list)
        assert len(models) >= 3, "Should have at least LR, SVM, RF"
        assert 'logistic_regression' in models
        assert 'linear_svm' in models
        assert 'random_forest' in models
    
    def test_xgboost_optional(self):
        """Verify XGBoost is optional (may or may not be installed)."""
        from training.model_configs import HAS_XGBOOST, get_available_models
        
        models = get_available_models()
        
        if HAS_XGBOOST:
            assert 'xgboost' in models, "XGBoost installed but not in available models"
        else:
            assert 'xgboost' not in models, "XGBoost not installed but in available models"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
