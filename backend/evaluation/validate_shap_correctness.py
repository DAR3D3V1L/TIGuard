#!/usr/bin/env python3
"""
SHAP Correctness Validation Script - Research Objective 3

Purpose:
    Validate that SHAP attributions are computed correctly and consistently
    for the TIGuard classifier.

Tests:
    1. Shape validation: SHAP values shape (n_samples, 384)
    2. Finite values: No NaN or inf in SHAP values
    3. Additivity: base_value + sum(shap_values) ≈ model_output (probability space)
    4. Consistency: Same input → same SHAP values (repeatability)
    5. Class indexing: SHAP values for malicious class (index 1)
    6. Benign vs malicious patterns: Different SHAP signatures

Usage:
    python validate_shap_correctness.py --num-samples 100 --output validation_report.json
"""

import sys
import json
import argparse
import logging
from pathlib import Path
from typing import Dict, Any, List
from datetime import datetime

import numpy as np
from sklearn.metrics import roc_auc_score
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from classifier import MaliciousnessClassifier

logger = logging.getLogger("validate_shap")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)


class SHAPCorrectnessValidator:
    """Validate SHAP implementation correctness."""
    
    def __init__(self, model_path: Path, background_path: Path):
        """Initialize validator with trained model."""
        logger.info("Initializing SHAP correctness validator...")
        
        # Load classifier
        self.classifier = MaliciousnessClassifier()
        self.classifier.load(model_path)
        logger.info(f"✓ Loaded classifier from {model_path.name}")
        
        # Initialize SHAP explainer
        X_background = np.load(background_path)
        self.classifier.initialize_shap_explainer(X_background, max_samples=100)
        logger.info("✓ SHAP explainer initialized")
        
        self.results = {
            "timestamp": datetime.now().isoformat(),
            "model": str(model_path),
            "tests": {}
        }
    
    def test_shape_validation(self, X: np.ndarray) -> Dict[str, Any]:
        """Test 1: Validate SHAP values shape."""
        logger.info("Test 1: Shape validation...")
        
        shap_vals, base_vals = self.classifier.compute_shap_attributions(X)
        
        expected_shape = (len(X), 384)
        actual_shape = shap_vals.shape if shap_vals is not None else None
        
        passed = (actual_shape == expected_shape)
        
        result = {
            "test_name": "Shape Validation",
            "passed": bool(passed),
            "expected_shape": list(expected_shape),
            "actual_shape": list(actual_shape) if actual_shape else None,
            "num_samples": len(X)
        }
        
        logger.info(f"  Expected: {expected_shape}, Actual: {actual_shape} - {'PASS' if passed else 'FAIL'}")
        return result
    
    def test_finite_values(self, X: np.ndarray) -> Dict[str, Any]:
        """Test 2: Validate all SHAP values are finite."""
        logger.info("Test 2: Finite values check...")
        
        shap_vals, _ = self.classifier.compute_shap_attributions(X)
        
        all_finite = np.all(np.isfinite(shap_vals)) if shap_vals is not None else False
        num_nan = int(np.sum(np.isnan(shap_vals))) if shap_vals is not None else 0
        num_inf = int(np.sum(np.isinf(shap_vals))) if shap_vals is not None else 0
        
        result = {
            "test_name": "Finite Values",
            "passed": bool(all_finite),
            "num_nan": num_nan,
            "num_inf": num_inf,
            "total_values": int(shap_vals.size) if shap_vals is not None else 0
        }
        
        logger.info(f"  NaN: {num_nan}, Inf: {num_inf} - {'PASS' if all_finite else 'FAIL'}")
        return result
    
    def test_additivity(self, X: np.ndarray, tolerance: float = 0.01) -> Dict[str, Any]:
        """
        Test 3: Validate TreeSHAP additivity property.
        
        For TreeSHAP with probability output:
            base_value + sum(shap_values) ≈ predicted_probability
        
        Note: TreeExplainer with model_output='probability' returns probability-space values,
              not log-odds. The sum should equal the predicted probability directly.
        """
        logger.info("Test 3: Additivity check...")
        
        shap_vals, base_vals = self.classifier.compute_shap_attributions(X)
        proba = self.classifier.predict_proba(X)
        predicted_probs = proba[:, 1]  # Malicious class probability
        
        if shap_vals is None or base_vals is None:
            return {
                "test_name": "Additivity",
                "passed": False,
                "error": "SHAP values or base values are None"
            }
        
        # Compute: base_value + sum(shap_values) for each sample
        shap_sums = np.sum(shap_vals, axis=1)
        reconstructed = base_vals + shap_sums
        
        # Compare with predicted probabilities
        errors = np.abs(reconstructed - predicted_probs)
        max_error = float(np.max(errors))
        mean_error = float(np.mean(errors))
        median_error = float(np.median(errors))
        
        passed = (max_error <= tolerance)
        
        result = {
            "test_name": "Additivity",
            "passed": bool(passed),
            "max_error": max_error,
            "mean_error": mean_error,
            "median_error": median_error,
            "tolerance": tolerance,
            "num_samples": len(X),
            "note": "TreeSHAP returns probability-space values (not log-odds)"
        }
        
        logger.info(f"  Max error: {max_error:.6f}, Mean error: {mean_error:.6f} - {'PASS' if passed else 'FAIL'}")
        return result
    
    def test_consistency(self, X: np.ndarray, num_repeats: int = 3) -> Dict[str, Any]:
        """Test 4: Validate SHAP values are consistent across repeated calls."""
        logger.info("Test 4: Consistency/repeatability check...")
        
        # Compute SHAP values multiple times
        shap_runs = []
        for i in range(num_repeats):
            shap_vals, _ = self.classifier.compute_shap_attributions(X)
            if shap_vals is not None:
                shap_runs.append(shap_vals)
        
        if len(shap_runs) < 2:
            return {
                "test_name": "Consistency",
                "passed": False,
                "error": "Failed to compute SHAP values"
            }
        
        # Compare all pairs
        max_diff = 0.0
        for i in range(len(shap_runs) - 1):
            diff = np.max(np.abs(shap_runs[i] - shap_runs[i+1]))
            max_diff = max(max_diff, float(diff))
        
        # Allow very small numerical differences (1e-10)
        passed = (max_diff < 1e-10)
        
        result = {
            "test_name": "Consistency",
            "passed": bool(passed),
            "max_difference": max_diff,
            "num_repeats": num_repeats,
            "note": "Same input should produce identical SHAP values"
        }
        
        logger.info(f"  Max difference across {num_repeats} runs: {max_diff:.2e} - {'PASS' if passed else 'FAIL'}")
        return result
    
    def test_class_indexing(self, X: np.ndarray) -> Dict[str, Any]:
        """Test 5: Verify SHAP values correspond to malicious class (index 1)."""
        logger.info("Test 5: Class indexing verification...")
        
        shap_vals, base_vals = self.classifier.compute_shap_attributions(X)
        proba = self.classifier.predict_proba(X)
        
        # For samples with high malicious probability, SHAP sum should be positive
        # (base_value + shap_sum = high probability)
        high_malicious_mask = proba[:, 1] > 0.8
        num_high_malicious = int(np.sum(high_malicious_mask))
        
        if num_high_malicious == 0:
            return {
                "test_name": "Class Indexing",
                "passed": True,
                "note": "No high-confidence malicious samples in test set",
                "num_high_malicious": 0
            }
        
        shap_sums_high_mal = np.sum(shap_vals[high_malicious_mask], axis=1)
        
        # Base value is typically around 0.5 (prior), SHAP sum should push toward 1.0
        # So for high malicious (p > 0.8), we expect: base_value + shap_sum > 0.8
        reconstructed = base_vals[high_malicious_mask] + shap_sums_high_mal
        all_above_threshold = np.all(reconstructed > 0.7)
        
        result = {
            "test_name": "Class Indexing",
            "passed": bool(all_above_threshold),
            "num_high_malicious": num_high_malicious,
            "mean_reconstructed_prob": float(np.mean(reconstructed)),
            "note": "SHAP values should explain malicious class (index 1)"
        }
        
        logger.info(f"  High malicious samples: {num_high_malicious}, "
                   f"Mean reconstructed prob: {np.mean(reconstructed):.3f} - "
                   f"{'PASS' if all_above_threshold else 'FAIL'}")
        return result
    
    def test_pattern_separation(self, X: np.ndarray, y: np.ndarray) -> Dict[str, Any]:
        """Test 6: Verify benign and malicious samples have different SHAP patterns."""
        logger.info("Test 6: Benign vs malicious pattern separation...")
        
        shap_vals, _ = self.classifier.compute_shap_attributions(X)
        
        # Compute SHAP magnitude for each sample
        shap_magnitudes = np.linalg.norm(shap_vals, axis=1)
        
        benign_mags = shap_magnitudes[y == 0]
        malicious_mags = shap_magnitudes[y == 1]
        
        if len(benign_mags) == 0 or len(malicious_mags) == 0:
            return {
                "test_name": "Pattern Separation",
                "passed": False,
                "error": "Need both benign and malicious samples"
            }
        
        # Compute separation metrics
        mean_benign = float(np.mean(benign_mags))
        mean_malicious = float(np.mean(malicious_mags))
        std_benign = float(np.std(benign_mags))
        std_malicious = float(np.std(malicious_mags))
        
        # Cohen's d
        pooled_std = np.sqrt(((std_benign**2) * (len(benign_mags) - 1) + 
                              (std_malicious**2) * (len(malicious_mags) - 1)) /
                             (len(benign_mags) + len(malicious_mags) - 2))
        cohens_d = abs(mean_malicious - mean_benign) / pooled_std if pooled_std > 0 else 0.0
        
        # ROC-AUC (can SHAP magnitude distinguish classes?)
        try:
            auc = roc_auc_score(y, shap_magnitudes)
        except:
            auc = 0.5
        
        # Pass if Cohen's d > 0.2 (small effect) or AUC significantly better than random
        passed = (cohens_d > 0.2) or (abs(auc - 0.5) > 0.1)
        
        result = {
            "test_name": "Pattern Separation",
            "passed": bool(passed),
            "benign_mean_magnitude": mean_benign,
            "benign_std_magnitude": std_benign,
            "malicious_mean_magnitude": mean_malicious,
            "malicious_std_magnitude": std_malicious,
            "cohens_d": float(cohens_d),
            "roc_auc": float(auc),
            "num_benign": len(benign_mags),
            "num_malicious": len(malicious_mags),
            "note": "Different SHAP patterns indicate explainability"
        }
        
        logger.info(f"  Benign mean: {mean_benign:.4f}, Malicious mean: {mean_malicious:.4f}, "
                   f"Cohen's d: {cohens_d:.3f}, AUC: {auc:.3f} - {'PASS' if passed else 'FAIL'}")
        return result
    
    def run_all_tests(self, X: np.ndarray, y: np.ndarray) -> Dict[str, Any]:
        """Run all validation tests."""
        logger.info("="*80)
        logger.info("RUNNING SHAP CORRECTNESS VALIDATION")
        logger.info("="*80)
        
        self.results["tests"]["shape"] = self.test_shape_validation(X)
        self.results["tests"]["finite"] = self.test_finite_values(X)
        self.results["tests"]["additivity"] = self.test_additivity(X)
        self.results["tests"]["consistency"] = self.test_consistency(X[:10])  # Use subset for speed
        self.results["tests"]["class_indexing"] = self.test_class_indexing(X)
        self.results["tests"]["pattern_separation"] = self.test_pattern_separation(X, y)
        
        # Overall pass/fail
        all_passed = all(test.get("passed", False) for test in self.results["tests"].values())
        self.results["overall_passed"] = all_passed
        self.results["num_tests"] = len(self.results["tests"])
        self.results["num_passed"] = sum(1 for test in self.results["tests"].values() if test.get("passed", False))
        
        logger.info("="*80)
        logger.info(f"VALIDATION COMPLETE: {self.results['num_passed']}/{self.results['num_tests']} tests passed")
        logger.info("="*80)
        
        return self.results
    
    def print_summary(self):
        """Print validation summary to console."""
        print("\n" + "="*80)
        print("SHAP CORRECTNESS VALIDATION SUMMARY")
        print("="*80)
        
        for test_name, test_result in self.results["tests"].items():
            status = "[PASS]" if test_result.get("passed") else "[FAIL]"
            print(f"\n{status} - {test_result['test_name']}")
            
            # Print key metrics
            for key, value in test_result.items():
                if key in ("test_name", "passed", "note"):
                    continue
                if isinstance(value, float):
                    print(f"    {key}: {value:.6f}")
                else:
                    print(f"    {key}: {value}")
            
            if "note" in test_result:
                print(f"    Note: {test_result['note']}")
        
        print("\n" + "="*80)
        print(f"OVERALL: {self.results['num_passed']}/{self.results['num_tests']} tests passed")
        if self.results["overall_passed"]:
            print("[PASS] SHAP IMPLEMENTATION IS CORRECT")
        else:
            print("[WARN] SOME TESTS FAILED - REVIEW RESULTS")
        print("="*80)


def main():
    parser = argparse.ArgumentParser(
        description="Validate SHAP correctness for TIGuard classifier"
    )
    
    parser.add_argument("--model", type=Path,
                       default=Path(__file__).parent.parent / "models" / "rf_e1_natural_mixed_domain.pkl")
    parser.add_argument("--background", type=Path,
                       default=Path(__file__).parent.parent / "models" / "mixed_domain" / "X_train.npy")
    parser.add_argument("--test-embeddings", type=Path,
                       default=Path(__file__).parent.parent / "models" / "mixed_domain" / "X_test.npy")
    parser.add_argument("--test-labels", type=Path,
                       default=Path(__file__).parent.parent / "models" / "mixed_domain" / "y_test.npy")
    parser.add_argument("--num-samples", type=int, default=500,
                       help="Number of test samples to validate (default: 500)")
    parser.add_argument("--output", type=Path,
                       default=Path("shap_validation_report.json"))
    
    args = parser.parse_args()
    
    # Load test data
    logger.info(f"Loading test data from {args.test_embeddings}")
    X_test = np.load(args.test_embeddings)
    y_test = np.load(args.test_labels)
    
    # Sample subset for validation
    if args.num_samples < len(X_test):
        # Stratified sample (maintain class balance)
        benign_indices = np.where(y_test == 0)[0]
        malicious_indices = np.where(y_test == 1)[0]
        
        num_benign = int(args.num_samples * len(benign_indices) / len(y_test))
        num_malicious = args.num_samples - num_benign
        
        selected_benign = np.random.choice(benign_indices, num_benign, replace=False)
        selected_malicious = np.random.choice(malicious_indices, num_malicious, replace=False)
        
        indices = np.concatenate([selected_benign, selected_malicious])
        np.random.shuffle(indices)
        
        X_test = X_test[indices]
        y_test = y_test[indices]
    
    logger.info(f"Using {len(X_test)} test samples (benign: {np.sum(y_test==0)}, malicious: {np.sum(y_test==1)})")
    
    # Run validation
    validator = SHAPCorrectnessValidator(args.model, args.background)
    results = validator.run_all_tests(X_test, y_test)
    
    # Print summary
    validator.print_summary()
    
    # Save results
    with open(args.output, 'w') as f:
        json.dump(results, f, indent=2)
    
    logger.info(f"\n✓ Validation results saved to {args.output}")
    
    # Exit code
    sys.exit(0 if results["overall_passed"] else 1)


if __name__ == "__main__":
    main()
