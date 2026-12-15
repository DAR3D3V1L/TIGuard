"""
Generate Benign SHAP Reference for Objective 4

Purpose:
    Build a BenignReferenceProfile from TRAINING data only, using the current
    RF E1 model. This serves as the reference distribution for anomaly detection.

Requirements:
    - Use train.json (benign samples only, label=0)
    - Use rf_e1_natural_mixed_domain.pkl (current active model)
    - Use current MiniLM embedding pipeline
    - Compute mean, std, and inverse covariance of SHAP values
    - Save versioned artifact (do not overwrite existing)
    - Document: num_samples, domains, model_hash, timestamp

Usage:
    python backend/evaluation/generate_benign_reference.py
"""

import json
import logging
import pickle
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List

import numpy as np
from tqdm import tqdm

# Add backend to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from app.config import Settings
from src.classifier import MaliciousnessClassifier
from src.embedding import EmbeddingExtractor
from src.shap_anomaly import BenignReferenceProfile

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def load_training_data(train_path: Path) -> List[Dict]:
    """Load training data and filter for benign samples only."""
    logger.info(f"Loading training data from {train_path}")
    with open(train_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    
    # Filter benign only
    benign = [sample for sample in data if sample["label"] == 0]
    logger.info(f"Total samples: {len(data)}, Benign: {len(benign)}, Malicious: {len(data) - len(benign)}")
    
    return benign


def extract_texts(samples: List[Dict]) -> List[str]:
    """Extract text field from samples."""
    texts = []
    for sample in samples:
        # InjecAgent uses tool_output_text
        text = sample.get("tool_output_text", "")
        if not text:
            # Fallback to other possible fields
            text = sample.get("text", sample.get("prompt", ""))
        texts.append(text)
    return texts


def compute_shap_values_batch(
    texts: List[str],
    embedder: EmbeddingExtractor,
    classifier: MaliciousnessClassifier,
    batch_size: int = 50
) -> np.ndarray:
    """
    Compute SHAP values for a list of texts in batches.
    
    Returns:
        np.ndarray of shape (n_samples, 384)
    """
    logger.info(f"Computing SHAP values for {len(texts)} samples (batch_size={batch_size})")
    
    # First, extract all embeddings
    logger.info("Extracting embeddings...")
    all_embeddings = []
    for i in tqdm(range(0, len(texts), batch_size), desc="Embedding extraction"):
        batch_texts = texts[i:i+batch_size]
        batch_embeddings = embedder.embed(batch_texts, batch_size=batch_size)
        all_embeddings.append(batch_embeddings)
    
    all_embeddings = np.vstack(all_embeddings)
    logger.info(f"Embeddings shape: {all_embeddings.shape}")
    
    # Initialize SHAP explainer with a background sample (100 samples)
    logger.info("Initializing SHAP explainer with background sample...")
    background_sample = all_embeddings[:100]
    success = classifier.initialize_shap_explainer(X_background=background_sample, max_samples=100)
    if not success:
        raise RuntimeError("Failed to initialize SHAP explainer")
    
    # Compute SHAP values in batches
    logger.info("Computing SHAP attributions...")
    all_shap = []
    for i in tqdm(range(0, len(all_embeddings), batch_size), desc="SHAP computation"):
        batch_emb = all_embeddings[i:i+batch_size]
        shap_vals, _ = classifier.compute_shap_attributions(batch_emb)
        all_shap.append(shap_vals)
    
    return np.vstack(all_shap)


def compute_model_hash(model_path: Path) -> str:
    """Compute a simple hash of model file for versioning."""
    import hashlib
    with open(model_path, "rb") as f:
        file_hash = hashlib.md5(f.read()).hexdigest()
    return file_hash[:16]  # First 16 chars


def main():
    # Paths
    base_dir = Path(__file__).parent.parent
    train_path = base_dir / "data" / "processed" / "train.json"
    model_path = base_dir / "models" / "rf_e1_natural_mixed_domain.pkl"
    
    # Output paths
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = base_dir / "models" / "objective4_artifacts"
    output_dir.mkdir(exist_ok=True, parents=True)
    
    reference_pkl = output_dir / f"benign_reference_{timestamp}.pkl"
    metadata_json = output_dir / f"benign_reference_{timestamp}_metadata.json"
    
    logger.info("="*80)
    logger.info("Research Objective 4: Benign SHAP Reference Generation")
    logger.info("="*80)
    logger.info(f"Model: {model_path}")
    logger.info(f"Training data: {train_path}")
    logger.info(f"Output: {reference_pkl}")
    
    # Verify files exist
    if not train_path.exists():
        raise FileNotFoundError(f"Training data not found: {train_path}")
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")
    
    # Load data
    benign_samples = load_training_data(train_path)
    texts = extract_texts(benign_samples)
    logger.info(f"Extracted {len(texts)} benign texts")
    
    # Check for empty texts
    empty_count = sum(1 for t in texts if len(t.strip()) == 0)
    if empty_count > 0:
        logger.warning(f"Found {empty_count} empty texts - filtering out")
        benign_samples = [s for s, t in zip(benign_samples, texts) if len(t.strip()) > 0]
        texts = [t for t in texts if len(t.strip()) > 0]
    
    # Domain distribution
    domains = {}
    for sample in benign_samples:
        domain = sample.get("dataset_source", "unknown")
        domains[domain] = domains.get(domain, 0) + 1
    logger.info(f"Domain distribution: {domains}")
    
    # Initialize models
    logger.info("Loading embedding model and classifier...")
    config = Settings()
    embedder = EmbeddingExtractor(model_name=config.embedding_model)
    
    # Load classifier
    classifier = MaliciousnessClassifier()
    classifier.load(model_path)
    
    # Compute SHAP values
    logger.info("Computing SHAP values for benign training samples...")
    shap_matrix = compute_shap_values_batch(texts, embedder, classifier, batch_size=50)
    logger.info(f"SHAP matrix shape: {shap_matrix.shape}")
    
    # Build benign reference profile
    logger.info("Building BenignReferenceProfile...")
    profile = BenignReferenceProfile.from_shap_matrix(shap_matrix)
    logger.info(f"Profile stats:")
    logger.info(f"  - num_samples: {profile.num_samples}")
    logger.info(f"  - mean shape: {profile.mean.shape}")
    logger.info(f"  - std shape: {profile.std.shape}")
    logger.info(f"  - cov_inv shape: {profile.cov_inv.shape if profile.cov_inv is not None else 'None'}")
    logger.info(f"  - mean SHAP magnitude: {np.abs(profile.mean).sum():.6f}")
    logger.info(f"  - mean std: {profile.std.mean():.6f}")
    
    # Compute condition number of covariance
    if profile.cov_inv is not None:
        try:
            cov = np.linalg.inv(profile.cov_inv)
            cond_number = np.linalg.cond(cov)
            logger.info(f"  - covariance condition number: {cond_number:.2e}")
            if cond_number > 1e10:
                logger.warning("Covariance matrix is ill-conditioned - Mahalanobis may be unstable")
        except:
            logger.warning("Could not compute condition number")
    
    # Save profile
    logger.info(f"Saving profile to {reference_pkl}")
    with open(reference_pkl, "wb") as f:
        pickle.dump(profile, f)
    
    # Save metadata
    model_hash = compute_model_hash(model_path)
    metadata = {
        "timestamp": timestamp,
        "datetime": datetime.now().isoformat(),
        "model_path": str(model_path),
        "model_hash": model_hash,
        "model_size_mb": model_path.stat().st_size / (1024 * 1024),
        "train_data_path": str(train_path),
        "num_benign_samples": len(benign_samples),
        "domain_distribution": domains,
        "shap_matrix_shape": list(shap_matrix.shape),
        "profile": {
            "num_samples": profile.num_samples,
            "mean_shape": list(profile.mean.shape),
            "std_shape": list(profile.std.shape),
            "cov_inv_shape": list(profile.cov_inv.shape) if profile.cov_inv is not None else None,
            "mean_magnitude": float(np.abs(profile.mean).sum()),
            "mean_std": float(profile.std.mean()),
            "top_10_dimensions_by_abs_mean": [int(i) for i in np.argsort(np.abs(profile.mean))[-10:][::-1]],
            "top_10_dimensions_by_std": [int(i) for i in np.argsort(profile.std)[-10:][::-1]],
        },
        "config": {
            "embedding_model": config.embedding_model,
            "classifier_threshold": config.classifier_threshold,
            "embedding_dimensions": 384,
            "regularization": 1e-6,
        },
        "output_files": {
            "profile_pkl": str(reference_pkl),
            "metadata_json": str(metadata_json),
        }
    }
    
    logger.info(f"Saving metadata to {metadata_json}")
    with open(metadata_json, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    
    logger.info("="*80)
    logger.info("Benign reference generation complete!")
    logger.info(f"Profile: {reference_pkl}")
    logger.info(f"Metadata: {metadata_json}")
    logger.info("="*80)
    
    # Print summary
    print("\n" + "="*80)
    print("BENIGN REFERENCE PROFILE SUMMARY")
    print("="*80)
    print(f"Samples: {profile.num_samples}")
    print(f"Domains: {domains}")
    print(f"Mean SHAP magnitude: {np.abs(profile.mean).sum():.6f}")
    print(f"Mean std: {profile.std.mean():.6f}")
    print(f"Top 10 dimensions (by |mean|): {metadata['profile']['top_10_dimensions_by_abs_mean']}")
    print(f"Top 10 dimensions (by std): {metadata['profile']['top_10_dimensions_by_std']}")
    print("="*80)


if __name__ == "__main__":
    main()
