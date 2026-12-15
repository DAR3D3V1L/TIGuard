"""
Extended sklearn cross-version verification using real validation embeddings.

Samples from actual validation set including benign and malicious predictions,
with examples near the 0.60 threshold.
"""
import sys
import json
import hashlib
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


def load_validation_embeddings():
    """Load pre-computed validation embeddings if available, else compute them."""
    # Check for cached embeddings first
    cache_path = Path(__file__).parent.parent / "data" / "embeddings" / "val_embeddings.npy"
    
    if cache_path.exists():
        print(f"   Loading cached embeddings: {cache_path}")
        embeddings = np.load(cache_path)
        
        # Load labels
        val_data_path = Path(__file__).parent.parent / "data" / "processed" / "val_clean.json"
        with open(val_data_path, 'r') as f:
            records = json.load(f)
        labels = np.array([r['label'] for r in records])
        
        return embeddings, labels
    
    # Compute embeddings from scratch
    print(f"   Computing embeddings from validation data...")
    from embedding import EmbeddingExtractor
    
    val_data_path = Path(__file__).parent.parent / "data" / "processed" / "val_clean.json"
    with open(val_data_path, 'r') as f:
        records = json.load(f)
    
    texts = [r['tool_output_text'] for r in records]
    labels = np.array([r['label'] for r in records])
    
    embedder = EmbeddingExtractor()
    embeddings = embedder.embed(texts, batch_size=32, show_progress_bar=True)
    
    # Cache for future use
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache_path, embeddings)
    print(f"   Cached embeddings to: {cache_path}")
    
    return embeddings, labels


def select_representative_samples(embeddings, labels, model, n_samples=50, seed=42):
    """
    Select representative samples covering:
    - Benign predictions (< 0.60)
    - Malicious predictions (>= 0.60)
    - Near-threshold predictions (0.55-0.65)
    """
    rng = np.random.RandomState(seed)
    
    # Get predictions
    probs = model.predict_proba(embeddings)
    p_malicious = probs[:, 1]
    
    # Categorize samples
    benign_pred = np.where(p_malicious < 0.60)[0]
    malicious_pred = np.where(p_malicious >= 0.60)[0]
    near_threshold = np.where((p_malicious >= 0.55) & (p_malicious <= 0.65))[0]
    
    print(f"   Total samples: {len(embeddings)}")
    print(f"   Benign predictions (< 0.60): {len(benign_pred)}")
    print(f"   Malicious predictions (>= 0.60): {len(malicious_pred)}")
    print(f"   Near threshold (0.55-0.65): {len(near_threshold)}")
    
    # Sample from each category
    n_benign = min(15, len(benign_pred))
    n_malicious = min(15, len(malicious_pred))
    n_threshold = min(20, len(near_threshold))
    
    selected_indices = []
    
    if len(benign_pred) > 0:
        selected_indices.extend(rng.choice(benign_pred, size=n_benign, replace=False))
    
    if len(malicious_pred) > 0:
        selected_indices.extend(rng.choice(malicious_pred, size=n_malicious, replace=False))
    
    if len(near_threshold) > 0:
        # Prioritize threshold samples
        selected_indices.extend(rng.choice(near_threshold, size=n_threshold, replace=False))
    
    # Remove duplicates and limit to n_samples
    selected_indices = list(set(selected_indices))[:n_samples]
    selected_indices.sort()
    
    return selected_indices


def run_extended_comparison():
    """Run extended cross-version comparison on validation data."""
    import sklearn
    import joblib
    
    print("=" * 70)
    print("EXTENDED SKLEARN CROSS-VERSION COMPARISON")
    print("=" * 70)
    
    print(f"\nEnvironment: sklearn {sklearn.__version__}, Python {sys.version.split()[0]}")
    
    # Load model
    model_path = Path(__file__).parent.parent / "models" / "rf_e1_natural_mixed_domain.pkl"
    print(f"\nLoading model: {model_path.name}")
    model = joblib.load(model_path)
    
    # Compute model checksum
    import hashlib
    with open(model_path, 'rb') as f:
        model_checksum = hashlib.sha256(f.read()).hexdigest()
    print(f"Model checksum: {model_checksum[:16]}...")
    
    # Load validation embeddings
    print(f"\nLoading validation data:")
    embeddings, labels = load_validation_embeddings()
    print(f"   Embeddings shape: {embeddings.shape}")
    print(f"   Labels: {np.bincount(labels)} (0=benign, 1=malicious)")
    
    # Select representative samples
    print(f"\nSelecting representative samples:")
    selected_indices = select_representative_samples(embeddings, labels, model, n_samples=50, seed=42)
    
    X_test = embeddings[selected_indices]
    y_test = labels[selected_indices]
    
    print(f"   Selected {len(selected_indices)} samples")
    print(f"   Selected labels: {np.bincount(y_test)}")
    
    # Compute input hash
    input_hash = hashlib.sha256(X_test.tobytes()).hexdigest()
    print(f"   Input hash: {input_hash[:16]}...")
    
    # Run predictions
    print(f"\nRunning predictions on selected samples:")
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)
    
    print(f"   Predictions shape: {predictions.shape}")
    print(f"   Probabilities shape: {probabilities.shape}")
    
    # Analyze predictions
    p_malicious = probabilities[:, 1]
    threshold = 0.60
    
    benign_count = np.sum(predictions == 0)
    malicious_count = np.sum(predictions == 1)
    near_threshold_count = np.sum((p_malicious >= 0.55) & (p_malicious <= 0.65))
    
    print(f"\n   Predicted benign: {benign_count}")
    print(f"   Predicted malicious: {malicious_count}")
    print(f"   Near threshold (0.55-0.65): {near_threshold_count}")
    print(f"   Min p_malicious: {np.min(p_malicious):.6f}")
    print(f"   Max p_malicious: {np.max(p_malicious):.6f}")
    print(f"   Threshold: {threshold}")
    
    # Show some examples
    print(f"\nSample predictions (first 5):")
    for i in range(min(5, len(predictions))):
        print(f"   Sample {selected_indices[i]:3d}: true={y_test[i]}, "
              f"pred={predictions[i]}, p_mal={p_malicious[i]:.6f}")
    
    # Save results
    results = {
        "sklearn_version": sklearn.__version__,
        "python_version": sys.version,
        "numpy_version": np.__version__,
        "model_checksum": model_checksum,
        "n_samples": len(selected_indices),
        "selected_indices": [int(x) for x in selected_indices],
        "input_hash": input_hash,
        "true_labels": [int(x) for x in y_test.tolist()],
        "predictions": [int(x) for x in predictions.tolist()],
        "probabilities": probabilities.tolist(),
        "threshold": threshold,
    }
    
    output_file = Path(__file__).parent / f"sklearn_extended_{sklearn.__version__.replace('.', '')}_results.json"
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\nResults saved to: {output_file.name}")
    print("=" * 70)
    
    return results


if __name__ == "__main__":
    run_extended_comparison()
