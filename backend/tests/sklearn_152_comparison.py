"""
Sklearn 1.5.2 Companion Script

Runs predictions in isolated sklearn 1.5.2 environment for comparison.
Must be executed with Python 3.13 + sklearn 1.5.2.
"""
import sys
import json
import hashlib
import numpy as np
from pathlib import Path


def get_model_checksum(model_path):
    """Compute SHA256 checksum of model file."""
    sha256_hash = hashlib.sha256()
    with open(model_path, "rb") as f:
        for byte_block in iter(lambda: f.read(4096), b""):
            sha256_hash.update(byte_block)
    return sha256_hash.hexdigest()


def generate_test_embeddings(n_samples=10, seed=42):
    """Generate fixed test embeddings (384-dimensional) - MUST MATCH main script."""
    rng = np.random.RandomState(seed)
    embeddings = rng.randn(n_samples, 384)
    return embeddings


def run_predictions_sklearn_152():
    """Run predictions in sklearn 1.5.2 environment."""
    import sklearn
    import joblib
    
    print(f"\n=== Sklearn 1.5.2 Environment ===")
    print(f"Python version: {sys.version}")
    print(f"Sklearn version: {sklearn.__version__}")
    print(f"NumPy version: {np.__version__}")
    
    # Verify sklearn version
    if not sklearn.__version__.startswith("1.5.2"):
        raise RuntimeError(f"Expected sklearn 1.5.2, got {sklearn.__version__}")
    
    # Load model from project directory
    # Adjust path relative to test location
    model_path = Path(__file__).parent.parent / "models" / "rf_e1_natural_mixed_domain.pkl"
    print(f"Loading model: {model_path}")
    
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")
    
    model = joblib.load(model_path)
    print(f"Model loaded: {type(model).__name__}")
    
    # Compute model checksum
    checksum = get_model_checksum(model_path)
    print(f"Model checksum (SHA256): {checksum[:16]}...")
    
    # Generate test embeddings (SAME seed as main script)
    X_test = generate_test_embeddings(n_samples=10, seed=42)
    print(f"Test embeddings shape: {X_test.shape}")
    
    # Verify embeddings hash
    embeddings_hash = hashlib.sha256(X_test.tobytes()).hexdigest()
    print(f"Test embeddings hash: {embeddings_hash[:16]}...")
    
    # Run predictions
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)
    
    print(f"\nPredictions (class labels): {predictions}")
    print(f"Probabilities shape: {probabilities.shape}")
    print(f"Sample probabilities (first 3):")
    for i in range(min(3, len(probabilities))):
        print(f"  Sample {i}: benign={probabilities[i][0]:.6f}, malicious={probabilities[i][1]:.6f}")
    
    # Return results
    return {
        "sklearn_version": sklearn.__version__,
        "python_version": sys.version,
        "numpy_version": np.__version__,
        "model_checksum": checksum,
        "predictions": predictions.tolist(),
        "probabilities": probabilities.tolist(),
        "test_embeddings_hash": embeddings_hash
    }


def save_results(results, filename="sklearn_152_results.json"):
    """Save results to JSON file."""
    output_path = Path(__file__).parent / filename
    with open(output_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to: {output_path}")
    return output_path


if __name__ == "__main__":
    print("=" * 70)
    print("Sklearn 1.5.2 Predictions")
    print("=" * 70)
    
    try:
        # Run predictions in sklearn 1.5.2
        results_152 = run_predictions_sklearn_152()
        
        # Save results
        output_file = save_results(results_152, "sklearn_152_results.json")
        
        print("\n" + "=" * 70)
        print("Sklearn 1.5.2 predictions complete.")
        print("=" * 70)
        
    except Exception as e:
        print(f"\nERROR: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
