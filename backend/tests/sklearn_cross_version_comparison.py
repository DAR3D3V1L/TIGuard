"""
Sklearn Cross-Version Compatibility Verification

Compares predictions from RF E1 Natural model across sklearn versions:
- Training version: 1.5.2
- Current runtime: 1.9.1

Runs in isolated environment with sklearn 1.5.2 (Python 3.13) and
compares against current environment (1.9.1, Python 3.14).

This is an independent verification, NOT a unit test.
"""
import sys
import json
import hashlib
import numpy as np
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


def get_model_checksum(model_path):
    """Compute SHA256 checksum of model file."""
    sha256_hash = hashlib.sha256()
    with open(model_path, "rb") as f:
        # Read in 4K chunks
        for byte_block in iter(lambda: f.read(4096), b""):
            sha256_hash.update(byte_block)
    return sha256_hash.hexdigest()


def generate_test_embeddings(n_samples=10, seed=42):
    """Generate fixed test embeddings (384-dimensional)."""
    rng = np.random.RandomState(seed)
    embeddings = rng.randn(n_samples, 384)
    return embeddings


def run_predictions_current_env():
    """Run predictions in current environment (sklearn 1.9.1)."""
    import sklearn
    import joblib
    
    print(f"\n=== Current Environment ===")
    print(f"Python version: {sys.version}")
    print(f"Sklearn version: {sklearn.__version__}")
    print(f"NumPy version: {np.__version__}")
    
    # Load model
    model_path = Path(__file__).parent.parent / "models" / "rf_e1_natural_mixed_domain.pkl"
    print(f"Loading model: {model_path}")
    
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")
    
    model = joblib.load(model_path)
    print(f"Model loaded: {type(model).__name__}")
    
    # Compute model checksum
    checksum = get_model_checksum(model_path)
    print(f"Model checksum (SHA256): {checksum[:16]}...")
    
    # Generate test embeddings
    X_test = generate_test_embeddings(n_samples=10, seed=42)
    print(f"Test embeddings shape: {X_test.shape}")
    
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
        "test_embeddings_hash": hashlib.sha256(X_test.tobytes()).hexdigest()
    }


def save_results(results, filename="sklearn_191_results.json"):
    """Save results to JSON file."""
    output_path = Path(__file__).parent / filename
    with open(output_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to: {output_path}")
    return output_path


if __name__ == "__main__":
    print("=" * 70)
    print("Sklearn Cross-Version Compatibility Verification")
    print("=" * 70)
    
    # Run predictions in current environment
    results_current = run_predictions_current_env()
    
    # Save results
    output_file = save_results(results_current, "sklearn_191_results.json")
    
    print("\n" + "=" * 70)
    print("Current environment (sklearn 1.9.1) predictions complete.")
    print("Next: Run companion script in sklearn 1.5.2 environment")
    print("=" * 70)
