"""
Compare sklearn 1.5.2 vs 1.9.1 prediction results.

Analyzes differences in predictions and probabilities across versions.
"""
import sys
import json
import numpy as np
from pathlib import Path


def load_results(filename):
    """Load results JSON file."""
    path = Path(__file__).parent / filename
    if not path.exists():
        raise FileNotFoundError(f"Results file not found: {path}")
    
    with open(path, 'r') as f:
        return json.load(f)


def compare_results(results_152, results_191):
    """Compare predictions from both sklearn versions."""
    print("\n" + "=" * 70)
    print("CROSS-VERSION COMPARISON REPORT")
    print("=" * 70)
    
    # 1. Environment comparison
    print("\n## 1. Environment Verification")
    print(f"Sklearn 1.5.2 environment: {results_152['sklearn_version']}")
    print(f"Sklearn 1.9.1 environment: {results_191['sklearn_version']}")
    print(f"NumPy 1.5.2 env: {results_152['numpy_version']}")
    print(f"NumPy 1.9.1 env: {results_191['numpy_version']}")
    
    # 2. Model integrity check
    print("\n## 2. Model Integrity Check")
    checksum_152 = results_152['model_checksum']
    checksum_191 = results_191['model_checksum']
    
    if checksum_152 == checksum_191:
        print(f"✓ Model checksums MATCH: {checksum_152[:16]}...")
        print("  Both environments loaded the identical model artifact.")
    else:
        print(f"✗ Model checksums DIFFER:")
        print(f"  1.5.2: {checksum_152}")
        print(f"  1.9.1: {checksum_191}")
        print("  WARNING: Different model files loaded!")
        return False
    
    # 3. Test embeddings check
    print("\n## 3. Test Embeddings Verification")
    hash_152 = results_152['test_embeddings_hash']
    hash_191 = results_191['test_embeddings_hash']
    
    if hash_152 == hash_191:
        print(f"✓ Test embeddings MATCH: {hash_152[:16]}...")
        print("  Both environments used identical input data.")
    else:
        print(f"✗ Test embeddings DIFFER:")
        print(f"  1.5.2: {hash_152}")
        print(f"  1.9.1: {hash_191}")
        print("  WARNING: Random seed mismatch!")
        return False
    
    # 4. Predictions comparison
    print("\n## 4. Predictions Comparison")
    preds_152 = np.array(results_152['predictions'])
    preds_191 = np.array(results_191['predictions'])
    
    if np.array_equal(preds_152, preds_191):
        print(f"✓ Predicted classes are IDENTICAL across versions")
        print(f"  All {len(preds_152)} predictions match exactly.")
    else:
        print(f"✗ Predicted classes DIFFER:")
        mismatches = np.where(preds_152 != preds_191)[0]
        print(f"  Mismatches at indices: {mismatches.tolist()}")
        for idx in mismatches:
            print(f"    Sample {idx}: 1.5.2={preds_152[idx]}, 1.9.1={preds_191[idx]}")
    
    # 5. Probabilities comparison
    print("\n## 5. Probabilities Comparison")
    probs_152 = np.array(results_152['probabilities'])
    probs_191 = np.array(results_191['probabilities'])
    
    # Compute differences
    abs_diff = np.abs(probs_152 - probs_191)
    max_abs_diff = np.max(abs_diff)
    mean_abs_diff = np.mean(abs_diff)
    
    print(f"Maximum absolute difference: {max_abs_diff:.10f}")
    print(f"Mean absolute difference: {mean_abs_diff:.10f}")
    
    # Check tolerance levels
    tolerances = [1e-10, 1e-8, 1e-6, 1e-4, 1e-2]
    for tol in tolerances:
        if max_abs_diff <= tol:
            print(f"✓ Probabilities match within tolerance: {tol}")
            break
    else:
        print(f"✗ Probabilities differ beyond tolerance: {tolerances[-1]}")
    
    # 6. Sample-by-sample comparison
    print("\n## 6. Sample-by-Sample Analysis")
    print("Sample | 1.5.2 (benign, malicious) | 1.9.1 (benign, malicious) | Max Diff")
    print("-" * 70)
    
    for i in range(len(probs_152)):
        p152 = probs_152[i]
        p191 = probs_191[i]
        diff = max(abs(p152[0] - p191[0]), abs(p152[1] - p191[1]))
        
        print(f"{i:6d} | ({p152[0]:.6f}, {p152[1]:.6f}) | "
              f"({p191[0]:.6f}, {p191[1]:.6f}) | {diff:.10f}")
    
    # 7. Threshold impact analysis
    print("\n## 7. Threshold Decision Impact (threshold=0.60)")
    threshold = 0.60
    
    # Count how many would be classified differently
    decisions_152 = (probs_152[:, 1] >= threshold).astype(int)
    decisions_191 = (probs_191[:, 1] >= threshold).astype(int)
    
    if np.array_equal(decisions_152, decisions_191):
        print(f"✓ Threshold decisions (malicious >= {threshold}) are IDENTICAL")
        print(f"  All {len(decisions_152)} samples would have same verdict.")
    else:
        print(f"✗ Threshold decisions DIFFER:")
        diff_indices = np.where(decisions_152 != decisions_191)[0]
        print(f"  Disagreements at {len(diff_indices)} samples: {diff_indices.tolist()}")
        for idx in diff_indices:
            print(f"    Sample {idx}: p_mal_152={probs_152[idx][1]:.6f}, "
                  f"p_mal_191={probs_191[idx][1]:.6f}")
    
    # 8. Final verdict
    print("\n" + "=" * 70)
    print("FINAL VERDICT")
    print("=" * 70)
    
    if (checksum_152 == checksum_191 and 
        hash_152 == hash_191 and
        np.allclose(probs_152, probs_191, atol=1e-6) and
        np.array_equal(decisions_152, decisions_191)):
        print("✓ CROSS-VERSION COMPATIBILITY VERIFIED")
        print("  - Model artifacts are identical")
        print("  - Test inputs are identical")
        print("  - Probabilities match within numerical tolerance (1e-6)")
        print("  - Threshold decisions are identical")
        print("  - sklearn 1.9.1 is SAFE for RF E1 model trained with 1.5.2")
        return True
    else:
        print("✗ CROSS-VERSION COMPATIBILITY CONCERNS DETECTED")
        print("  Review differences above.")
        return False


if __name__ == "__main__":
    try:
        # Load results from both environments
        results_152 = load_results("sklearn_152_results.json")
        results_191 = load_results("sklearn_191_results.json")
        
        # Compare
        success = compare_results(results_152, results_191)
        
        # Exit with appropriate code
        sys.exit(0 if success else 1)
        
    except FileNotFoundError as e:
        print(f"\nERROR: {e}")
        print("\nRun the following scripts first:")
        print("1. python tests/sklearn_cross_version_comparison.py  # In current env (1.9.1)")
        print("2. Run tests/sklearn_152_comparison.py in sklearn 1.5.2 environment")
        print("3. python tests/sklearn_compare_results.py  # This script")
        sys.exit(1)
    except Exception as e:
        print(f"\nERROR: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
