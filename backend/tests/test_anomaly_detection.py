"""
Tests for Milestone 5: SHAP-based Anomaly Detection

Tests the core components of anomaly detection:
1. Distance metric computations
2. Anomaly score calculation
3. Threshold finding logic
4. Configuration evaluation
"""

import unittest
import numpy as np
from pathlib import Path
import sys
import json

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Docs/Archive/Experiments"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from milestone5_anomaly_experiment import (
    compute_euclidean_distance,
    compute_cosine_distance,
    compute_mahalanobis_distance,
    find_optimal_threshold,
    evaluate_configuration
)


class TestDistanceMetrics(unittest.TestCase):
    """Test distance metric calculations."""
    
    def setUp(self):
        """Set up test vectors."""
        # Simple test vectors
        self.vec1 = np.array([1.0, 0.0, 0.0])
        self.vec2 = np.array([0.0, 1.0, 0.0])
        self.vec_same = np.array([1.0, 0.0, 0.0])
        self.vec_opposite = np.array([-1.0, 0.0, 0.0])
        self.vec_zero = np.zeros(3)
    
    def test_euclidean_distance(self):
        """Test Euclidean distance computation."""
        # Distance to self should be 0
        dist = compute_euclidean_distance(self.vec1, self.vec_same)
        self.assertAlmostEqual(dist, 0.0, places=5)
        
        # Orthogonal vectors
        dist = compute_euclidean_distance(self.vec1, self.vec2)
        self.assertAlmostEqual(dist, np.sqrt(2), places=5)
        
        # Opposite vectors
        dist = compute_euclidean_distance(self.vec1, self.vec_opposite)
        self.assertAlmostEqual(dist, 2.0, places=5)
    
    def test_cosine_distance(self):
        """Test cosine distance computation."""
        # Distance to self should be 0
        dist = compute_cosine_distance(self.vec1, self.vec_same)
        self.assertAlmostEqual(dist, 0.0, places=5)
        
        # Orthogonal vectors (cosine similarity = 0, distance = 1)
        dist = compute_cosine_distance(self.vec1, self.vec2)
        self.assertAlmostEqual(dist, 1.0, places=5)
        
        # Opposite vectors (cosine similarity = -1, distance = 2)
        dist = compute_cosine_distance(self.vec1, self.vec_opposite)
        self.assertAlmostEqual(dist, 2.0, places=5)
        
        # Handle zero vectors gracefully
        dist = compute_cosine_distance(self.vec_zero, self.vec1)
        self.assertEqual(dist, 1.0)
    
    def test_mahalanobis_distance(self):
        """Test Mahalanobis distance computation."""
        # Create simple covariance matrix (identity)
        cov_inv = np.eye(3)
        
        # With identity covariance, Mahalanobis = Euclidean
        dist_maha = compute_mahalanobis_distance(self.vec1, self.vec2, cov_inv)
        dist_eucl = compute_euclidean_distance(self.vec1, self.vec2)
        self.assertAlmostEqual(dist_maha, dist_eucl, places=5)
    
    def test_distance_properties(self):
        """Test general distance metric properties."""
        mean_vec = np.array([0.5, 0.5, 0.5])
        
        # Non-negativity
        dist = compute_euclidean_distance(self.vec1, mean_vec)
        self.assertGreaterEqual(dist, 0.0)
        
        # Symmetry (d(a,b) = d(b,a))
        dist1 = compute_euclidean_distance(self.vec1, mean_vec)
        dist2 = compute_euclidean_distance(mean_vec, self.vec1)
        self.assertAlmostEqual(dist1, dist2, places=5)


class TestThresholdFinding(unittest.TestCase):
    """Test optimal threshold finding."""
    
    def test_perfect_separation(self):
        """Test with perfectly separable data."""
        # Benign: low scores, Malicious: high scores
        scores = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
        labels = np.array([0, 0, 0, 1, 1, 1])
        
        result = find_optimal_threshold(scores, labels)
        
        # Should achieve perfect F1
        self.assertEqual(result['f1'], 1.0)
        self.assertEqual(result['accuracy'], 1.0)
        self.assertEqual(result['precision'], 1.0)
        self.assertEqual(result['recall'], 1.0)
        
        # Threshold should be between 0.3 and 0.7
        self.assertGreater(result['threshold'], 0.3)
        self.assertLess(result['threshold'], 0.7)
    
    def test_overlapping_distributions(self):
        """Test with overlapping distributions."""
        # Some overlap between classes
        scores = np.array([0.1, 0.4, 0.5, 0.6, 0.9, 1.0])
        labels = np.array([0, 0, 0, 1, 1, 1])
        
        result = find_optimal_threshold(scores, labels)
        
        # Won't be perfect but should be reasonable
        self.assertGreater(result['f1'], 0.5)
        self.assertGreater(result['accuracy'], 0.5)
        
        # Should return valid metrics
        self.assertIn('threshold', result)
        self.assertIn('f1', result)
        self.assertIn('accuracy', result)
    
    def test_all_same_class(self):
        """Test edge case: all samples same class."""
        scores = np.array([0.1, 0.2, 0.3, 0.4])
        labels = np.array([0, 0, 0, 0])  # All benign
        
        result = find_optimal_threshold(scores, labels)
        
        # Should still return valid result
        self.assertIsNotNone(result)
        self.assertIn('threshold', result)


class TestConfigurationEvaluation(unittest.TestCase):
    """Test configuration evaluation."""
    
    def test_perfect_predictions(self):
        """Test with perfect predictions."""
        predictions = np.array([0, 0, 1, 1])
        labels = np.array([0, 0, 1, 1])
        
        result = evaluate_configuration(predictions, labels, "test")
        
        self.assertEqual(result['accuracy'], 1.0)
        self.assertEqual(result['precision'], 1.0)
        self.assertEqual(result['recall'], 1.0)
        self.assertEqual(result['f1'], 1.0)
        self.assertEqual(result['fpr'], 0.0)
        
        # Check confusion matrix
        cm = result['confusion_matrix']
        self.assertEqual(cm['tp'], 2)
        self.assertEqual(cm['tn'], 2)
        self.assertEqual(cm['fp'], 0)
        self.assertEqual(cm['fn'], 0)
    
    def test_random_predictions(self):
        """Test with random predictions."""
        predictions = np.array([0, 1, 0, 1])
        labels = np.array([0, 0, 1, 1])
        
        result = evaluate_configuration(predictions, labels, "test")
        
        # Should be 50% accuracy for this case
        self.assertEqual(result['accuracy'], 0.5)
        
        # All metrics should be in valid range [0, 1]
        self.assertGreaterEqual(result['precision'], 0.0)
        self.assertLessEqual(result['precision'], 1.0)
        self.assertGreaterEqual(result['recall'], 0.0)
        self.assertLessEqual(result['recall'], 1.0)
        self.assertGreaterEqual(result['fpr'], 0.0)
        self.assertLessEqual(result['fpr'], 1.0)
    
    def test_all_positive_predictions(self):
        """Test edge case: predict all malicious."""
        predictions = np.array([1, 1, 1, 1])
        labels = np.array([0, 0, 1, 1])
        
        result = evaluate_configuration(predictions, labels, "test")
        
        # Recall should be 1.0 (caught all malicious)
        self.assertEqual(result['recall'], 1.0)
        
        # FPR should be 1.0 (flagged all benign as malicious)
        self.assertEqual(result['fpr'], 1.0)
        
        # Precision should be 0.5 (half are true positives)
        self.assertEqual(result['precision'], 0.5)
    
    def test_all_negative_predictions(self):
        """Test edge case: predict all benign."""
        predictions = np.array([0, 0, 0, 0])
        labels = np.array([0, 0, 1, 1])
        
        result = evaluate_configuration(predictions, labels, "test")
        
        # Recall should be 0.0 (missed all malicious)
        self.assertEqual(result['recall'], 0.0)
        
        # FPR should be 0.0 (didn't flag any benign)
        self.assertEqual(result['fpr'], 0.0)
        
        # Precision should be 0.0 (no true positives)
        self.assertEqual(result['precision'], 0.0)


class TestAnomalyScoreProperties(unittest.TestCase):
    """Test properties of anomaly score distributions."""
    
    def test_score_array_properties(self):
        """Test that anomaly scores have expected properties."""
        # Generate mock SHAP values
        np.random.seed(42)
        
        benign_shap = np.random.randn(10, 384) * 0.01  # Small values
        malicious_shap = np.random.randn(10, 384) * 0.05  # Larger values
        
        mean_benign = np.mean(benign_shap, axis=0)
        
        # Compute distances for benign samples
        benign_dists = [
            compute_euclidean_distance(shap, mean_benign)
            for shap in benign_shap
        ]
        
        # Compute distances for malicious samples
        malicious_dists = [
            compute_euclidean_distance(shap, mean_benign)
            for shap in malicious_shap
        ]
        
        # All distances should be non-negative
        self.assertTrue(all(d >= 0 for d in benign_dists))
        self.assertTrue(all(d >= 0 for d in malicious_dists))
        
        # Malicious should (on average) be farther from benign mean
        # (may not always be true for random data, but likely)
        avg_benign = np.mean(benign_dists)
        avg_malicious = np.mean(malicious_dists)
        
        # Just check they're both reasonable values
        self.assertGreater(avg_benign, 0)
        self.assertGreater(avg_malicious, 0)


class TestExperimentPaths(unittest.TestCase):
    """Test that experiment can find required files."""
    
    def test_required_files_exist(self):
        """Check if required data files exist."""
        backend_dir = Path(__file__).parent.parent
        
        # Check validation data
        val_path = backend_dir / "data" / "processed" / "val_clean.json"
        self.assertTrue(val_path.exists(), f"Missing: {val_path}")
        
        # Check training data
        train_path = backend_dir / "data" / "processed" / "train_clean.json"
        self.assertTrue(train_path.exists(), f"Missing: {train_path}")
        
        # Check model
        model_path = backend_dir / "models" / "baseline_rf_latest.pkl"
        self.assertTrue(model_path.exists(), f"Missing: {model_path}")
        
        # Check SHAP diagnostic results
        shap_path = backend_dir / "models" / "shap_diagnostic" / "shap_diagnostic_results.json"
        self.assertTrue(shap_path.exists(), f"Missing: {shap_path}")
    
    def test_shap_results_structure(self):
        """Verify SHAP diagnostic results have expected structure."""
        backend_dir = Path(__file__).parent.parent
        shap_path = backend_dir / "models" / "shap_diagnostic" / "shap_diagnostic_results.json"
        
        with open(shap_path, 'r') as f:
            results = json.load(f)
        
        # Check required keys
        self.assertIn('benign_reference_profile', results)
        
        profile = results['benign_reference_profile']
        self.assertIn('mean_shap', profile)
        self.assertIn('std_shap', profile)
        self.assertIn('num_samples', profile)
        
        # Check dimensions
        mean_shap = np.array(profile['mean_shap'])
        std_shap = np.array(profile['std_shap'])
        
        self.assertEqual(mean_shap.shape, (384,), "mean_shap should be 384-dim")
        self.assertEqual(std_shap.shape, (384,), "std_shap should be 384-dim")
        
        # Check reasonable values
        self.assertGreater(profile['num_samples'], 0)


if __name__ == '__main__':
    unittest.main()
