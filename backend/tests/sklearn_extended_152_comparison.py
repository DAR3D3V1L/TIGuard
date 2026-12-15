"""
Run extended comparison in sklearn 1.5.2 environment using same embeddings.

Must be run with Python 3.13 + sklearn 1.5.2.
Reuses embeddings and sample indices from sklearn 1.9.1 run.
"""
import sys
import json
import hashlib
import numpy as np
from pathlib import Path


def run_extended_152_comparison():
    """Run predictions in sklearn 1.5.2 on same embeddings as 1.9.1."""
    import sklearn
    import joblib
    
    print("=" * 70)
    print("EXTENDED SKLEARN 1.5.2 COMPARISON")
    print("=" * 70)
    
    # Verify sklearn version
    print(f"\nEnvironment: sklearn {sklearn.__version__}, Python {sys.version.split()[0]}")
    
    if not sklearn.__version__.startswith("1.5.2"):
        raise RuntimeError(f"Expected sklearn 1.5.2, got {sklearn.__version__}")
    
    # Load model
    model_path = Path(__file__).parent.parent / "models" / "rf_e1_natural_mixed_domain.pkl"
    print(f"\nLoading model: {model_path.name}")
    
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")
    
    model = joblib.load(model_path)
    print(f"Model loaded: {type(model).__name__}")
    
    # Compute model checksum
    with open(model_path, 'rb') as f:
        model_checksum = hashlib.sha256(f.read()).hexdigest()
    print(f"Model checksum: {model_checksum[:16]}...")
    
    # Load embeddings (computed in 1.9.1 environment)
    embeddings_path = Path(__file__).parent.parent / "data" / "embeddings" / "val_embeddings.npy"
    print(f"\nLoading cached embeddings: {embeddings_path.name}")
    
    if not embeddings_path.exists():
        raise FileNotFoundError(
            f"Embeddings not found. Run sklearn_extended_comparison.py in 1.9.1 environment first."
        )
    
    all_embeddings = np.load(embeddings_path)
    print(f"Loaded embeddings shape: {all_embeddings.shape}")
    
    # Load sample indices from 1.9.1 results
    results_191_path = Path(__file__).parent / "sklearn_extended_191_results.json"
    print(f"\nLoading 1.9.1 sample indices: {results_191_path.name}")
    
    if not results_191_path.exists():
        raise FileNotFoundError(
            f"1.9.1 results not found. Run sklearn_extended_comparison.py first."
        )
    
    with open(results_191_path, 'r') as f:
        results_191 = json.load(f)
    
    selected_indices = results_191['selected_indices']
    input_hash_191 = results_191['input_hash']
    
    print(f"Selected {len(selected_indices)} sample indices from 1.9.1 results")
    
    # Extract same samples
    X_test = all_embeddings[selected_indices]
    
    # Verify input hash matches 1.9.1
    input_hash = hashlib.sha256(X_test.tobytes()).hexdigest()
    print(f"Input hash (1.5.2): {input_hash[:16]}...")
    print(f"Input hash (1.9.1): {input_hash_191[:16]}...")
    
    if input_hash != input_hash_191:
        raise RuntimeError("Input hash mismatch! Embeddings are different.")
    
    print("✓ Input embeddings verified identical to 1.9.1")
    
    # Run predictions
    print(f"\nRunning predictions on {len(X_test)} samples:")
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)
    
    print(f"Predictions shape: {predictions.shape}")
    print(f"Probabilities shape: {probabilities.shape}")
    
    # Analyze
    p_malicious = probabilities[:, 1]
    threshold = 0.60
    
    benign_count = np.sum(predictions == 0)
    malicious_count = np.sum(predictions == 1)
    near_threshold = np.sum((p_malicious >= 0.55) & (p_malicious <= 0.65))
    
    print(f"\n  Predicted benign: {benign_count}")
    print(f"  Predicted malicious: {malicious_count}")
    print(f"  Near threshold (0.55-0.65): {near_threshold}")
    print(f"  Min p_malicious: {np.min(p_malicious):.6f}")
    print(f"  Max p_malicious: {np.max(p_malicious):.6f}")
    
    # Show samples
    print(f"\nSample predictions (first 5):")
    for i in range(min(5, len(predictions))):
        print(f"  Sample {selected_indices[i]:3d}: pred={predictions[i]}, "
              f"p_mal={p_malicious[i]:.6f}")
    
    # Save results
    results = {
        "sklearn_version": sklearn.__version__,
        "python_version": sys.version,
        "numpy_version": np.__version__,
        "model_checksum": model_checksum,
        "n_samples": len(selected_indices),
        "selected_indices": [int(x) for x in selected_indices],
        "input_hash": input_hash,
        "predictions": [int(x) for x in predictions.tolist()],
        "probabilities": probabilities.tolist(),
        "threshold": threshold,
    }
    
    output_file = Path(__file__).parent / "sklearn_extended_152_results.json"
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\nResults saved to: {output_file.name}")
    print("=" * 70)
    
    return results


if __name__ == "__main__":
    try:
        run_extended_152_comparison()
    except Exception as e:
        print(f"\nERROR: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
