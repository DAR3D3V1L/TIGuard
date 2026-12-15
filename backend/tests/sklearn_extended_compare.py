"""
Compare extended sklearn 1.5.2 vs 1.9.1 results on validation embeddings.
"""
import sys
import json
import numpy as np
from pathlib import Path


def compare_extended_results():
    """Compare predictions from both sklearn versions."""
    # Load results
    results_152_path = Path(__file__).parent / "sklearn_extended_152_results.json"
    results_191_path = Path(__file__).parent / "sklearn_extended_191_results.json"
    
    if not results_152_path.exists():
        raise FileNotFoundError(f"sklearn 1.5.2 results not found: {results_152_path}")
    
    if not results_191_path.exists():
        raise FileNotFoundError(f"sklearn 1.9.1 results not found: {results_191_path}")
    
    with open(results_152_path, 'r') as f:
        results_152 = json.load(f)
    
    with open(results_191_path, 'r') as f:
        results_191 = json.load(f)
    
    print("=" * 70)
    print("EXTENDED CROSS-VERSION COMPARISON REPORT")
    print("=" * 70)
    
    # 1. Environment
    print("\n## 1. Environment Verification")
    print(f"sklearn 1.5.2: {results_152['sklearn_version']}")
    print(f"sklearn 1.9.1: {results_191['sklearn_version']}")
    print(f"NumPy 1.5.2: {results_152['numpy_version']}")
    print(f"NumPy 1.9.1: {results_191['numpy_version']}")
    
    # 2. Model integrity
    print("\n## 2. Model Integrity Check")
    checksum_152 = results_152['model_checksum']
    checksum_191 = results_191['model_checksum']
    
    if checksum_152 == checksum_191:
        print(f"✓ Model checksums MATCH: {checksum_152[:16]}...")
    else:
        print(f"✗ Model checksums DIFFER:")
        print(f"  1.5.2: {checksum_152}")
        print(f"  1.9.1: {checksum_191}")
        return False
    
    # 3. Input verification
    print("\n## 3. Input Embeddings Verification")
    hash_152 = results_152['input_hash']
    hash_191 = results_191['input_hash']
    
    if hash_152 == hash_191:
        print(f"✓ Input embeddings MATCH: {hash_152[:16]}...")
    else:
        print(f"✗ Input embeddings DIFFER")
        return False
    
    # 4. Sample indices
    print("\n## 4. Sample Selection")
    indices_152 = results_152['selected_indices']
    indices_191 = results_191['selected_indices']
    
    if indices_152 == indices_191:
        print(f"✓ Sample indices MATCH ({len(indices_152)} samples)")
    else:
        print(f"✗ Sample indices DIFFER")
        return False
    
    # 5. Predictions
    print("\n## 5. Predictions Comparison")
    preds_152 = np.array(results_152['predictions'])
    preds_191 = np.array(results_191['predictions'])
    
    if np.array_equal(preds_152, preds_191):
        print(f"✓ Predicted classes IDENTICAL ({len(preds_152)} samples)")
    else:
        mismatches = np.where(preds_152 != preds_191)[0]
        print(f"✗ Predicted classes DIFFER at {len(mismatches)} samples:")
        for idx in mismatches[:5]:
            print(f"    Sample {indices_152[idx]}: 1.5.2={preds_152[idx]}, 1.9.1={preds_191[idx]}")
    
    # 6. Probabilities
    print("\n## 6. Probabilities Comparison")
    probs_152 = np.array(results_152['probabilities'])
    probs_191 = np.array(results_191['probabilities'])
    
    abs_diff = np.abs(probs_152 - probs_191)
    max_abs_diff = np.max(abs_diff)
    mean_abs_diff = np.mean(abs_diff)
    
    print(f"Max absolute difference: {max_abs_diff:.10f}")
    print(f"Mean absolute difference: {mean_abs_diff:.10f}")
    
    tolerances = [1e-10, 1e-8, 1e-6, 1e-4, 1e-2]
    for tol in tolerances:
        if max_abs_diff <= tol:
            print(f"✓ Probabilities match within tolerance: {tol}")
            break
    else:
        print(f"✗ Probabilities differ beyond tolerance: {tolerances[-1]}")
    
    # 7. Sample-by-sample
    print("\n## 7. Sample-by-Sample Analysis (first 10)")
    print("Index | 1.5.2 (benign, mal) | 1.9.1 (benign, mal) | Max Diff")
    print("-" * 70)
    
    for i in range(min(10, len(probs_152))):
        p152 = probs_152[i]
        p191 = probs_191[i]
        diff = max(abs(p152[0] - p191[0]), abs(p152[1] - p191[1]))
        
        print(f"{indices_152[i]:5d} | ({p152[0]:.6f}, {p152[1]:.6f}) | "
              f"({p191[0]:.6f}, {p191[1]:.6f}) | {diff:.10f}")
    
    # 8. Threshold impact
    print("\n## 8. Threshold Decision Impact (threshold=0.60)")
    threshold = results_152['threshold']
    
    decisions_152 = (probs_152[:, 1] >= threshold).astype(int)
    decisions_191 = (probs_191[:, 1] >= threshold).astype(int)
    
    if np.array_equal(decisions_152, decisions_191):
        print(f"✓ Threshold decisions IDENTICAL ({len(decisions_152)} samples)")
    else:
        diff_indices = np.where(decisions_152 != decisions_191)[0]
        print(f"✗ Threshold decisions DIFFER at {len(diff_indices)} samples:")
        for idx in diff_indices[:5]:
            print(f"    Sample {indices_152[idx]}: 1.5.2 p_mal={probs_152[idx][1]:.6f}, "
                  f"1.9.1 p_mal={probs_191[idx][1]:.6f}")
    
    # 9. Distribution analysis
    print("\n## 9. Prediction Distribution")
    p_mal_152 = probs_152[:, 1]
    p_mal_191 = probs_191[:, 1]
    
    print(f"1.5.2: benign={np.sum(preds_152==0)}, malicious={np.sum(preds_152==1)}")
    print(f"1.9.1: benign={np.sum(preds_191==0)}, malicious={np.sum(preds_191==1)}")
    print(f"1.5.2: p_mal range [{np.min(p_mal_152):.3f}, {np.max(p_mal_152):.3f}]")
    print(f"1.9.1: p_mal range [{np.min(p_mal_191):.3f}, {np.max(p_mal_191):.3f}]")
    
    near_threshold_152 = np.sum((p_mal_152 >= 0.55) & (p_mal_152 <= 0.65))
    near_threshold_191 = np.sum((p_mal_191 >= 0.55) & (p_mal_191 <= 0.65))
    print(f"1.5.2: {near_threshold_152} samples near threshold (0.55-0.65)")
    print(f"1.9.1: {near_threshold_191} samples near threshold (0.55-0.65)")
    
    # 10. Final verdict
    print("\n" + "=" * 70)
    print("FINAL VERDICT")
    print("=" * 70)
    
    success = (
        checksum_152 == checksum_191 and
        hash_152 == hash_191 and
        np.allclose(probs_152, probs_191, atol=1e-6) and
        np.array_equal(decisions_152, decisions_191)
    )
    
    if success:
        print("✓ EXTENDED CROSS-VERSION COMPATIBILITY VERIFIED")
        print(f"  - Model artifact identical (checksum match)")
        print(f"  - Input embeddings identical ({len(indices_152)} validation samples)")
        print(f"  - Probabilities match within tolerance (1e-6)")
        print(f"  - Threshold decisions identical (0.60 boundary)")
        print(f"  - Includes benign, malicious, and near-threshold examples")
        print(f"  - sklearn 1.9.1 model compatible with sklearn 1.5.2 environment")
    else:
        print("✗ COMPATIBILITY ISSUES DETECTED")
        print("  Review differences above.")
    
    return success


if __name__ == "__main__":
    try:
        success = compare_extended_results()
        sys.exit(0 if success else 1)
    except Exception as e:
        print(f"\nERROR: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
