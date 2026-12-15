"""
Baseline Classifier Training Script

Simple explanation:
This script trains a Random Forest classifier to detect prompt injection attacks.
It reads the cleaned data, converts text to embeddings, trains the model,
and evaluates it on the test set.

What it does:
1. Load cleaned data (train_clean.json, val_clean.json, test_clean.json)
2. Convert tool output text to embeddings using MiniLM
3. Train Random Forest on training embeddings
4. Evaluate on validation set (for monitoring)
5. Evaluate on test set (final performance)
6. Save the trained model and results
"""

import json
import logging
import argparse
import sys
from pathlib import Path
from datetime import datetime
import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score, roc_curve
)
import joblib

# Add src directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from embedding import EmbeddingExtractor
from classifier import MaliciousnessClassifier

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger("train")


def load_split(split_path: Path) -> tuple[list[str], np.ndarray]:
    """
    Load one data split.
    
    Simple explanation:
    Reads a JSON file with samples and extracts the text and labels.
    
    Args:
        split_path: Path to JSON file (e.g., train_clean.json)
    
    Returns:
        Tuple of (texts, labels)
        - texts: List of tool output strings
        - labels: NumPy array of 0s (benign) and 1s (malicious)
    """
    logger.info(f"Loading {split_path.name}...")
    
    with open(split_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    texts = [sample["tool_output_text"] for sample in data]
    labels = np.array([sample["label"] for sample in data])
    
    benign_count = (labels == 0).sum()
    malicious_count = (labels == 1).sum()
    
    logger.info(f"  Loaded {len(data)} samples")
    logger.info(f"  Benign: {benign_count} ({100*benign_count/len(data):.1f}%)")
    logger.info(f"  Malicious: {malicious_count} ({100*malicious_count/len(data):.1f}%)")
    
    return texts, labels


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_proba: np.ndarray) -> dict:
    """
    Compute comprehensive evaluation metrics.
    
    Simple explanation:
    Calculates how well the model performed: accuracy, precision, recall, F1, etc.
    
    Args:
        y_true: True labels (ground truth)
        y_pred: Predicted labels (model's predictions)
        y_proba: Predicted probabilities for malicious class
    
    Returns:
        Dictionary of metrics
    """
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_proba),
    }
    
    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    metrics["confusion_matrix"] = cm.tolist()
    metrics["tn"] = int(cm[0, 0])  # True negatives
    metrics["fp"] = int(cm[0, 1])  # False positives
    metrics["fn"] = int(cm[1, 0])  # False negatives
    metrics["tp"] = int(cm[1, 1])  # True positives
    
    return metrics


def print_metrics(split_name: str, metrics: dict):
    """
    Print metrics in a readable format.
    
    Simple explanation:
    Shows the evaluation results in a clear, easy-to-read way.
    """
    logger.info(f"\n{'='*60}")
    logger.info(f"{split_name} Results")
    logger.info(f"{'='*60}")
    logger.info(f"Accuracy:  {metrics['accuracy']:.4f}")
    logger.info(f"Precision: {metrics['precision']:.4f}  (of flagged attacks, how many were real)")
    logger.info(f"Recall:    {metrics['recall']:.4f}  (of real attacks, how many were caught)")
    logger.info(f"F1 Score:  {metrics['f1']:.4f}  (balanced measure)")
    logger.info(f"ROC-AUC:   {metrics['roc_auc']:.4f}  (probability ranking quality)")
    logger.info("")
    logger.info("Confusion Matrix:")
    logger.info(f"  True Negatives:  {metrics['tn']:4d}  (correctly identified benign)")
    logger.info(f"  False Positives: {metrics['fp']:4d}  (benign flagged as attack)")
    logger.info(f"  False Negatives: {metrics['fn']:4d}  (attack missed)")
    logger.info(f"  True Positives:  {metrics['tp']:4d}  (correctly caught attacks)")
    logger.info(f"{'='*60}\n")


def save_results(output_dir: Path, results: dict):
    """
    Save training results to JSON.
    
    Simple explanation:
    Writes all metrics, model info, and metadata to a JSON file for later reference.
    """
    output_path = output_dir / "training_results.json"
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    logger.info(f"Results saved to {output_path}")


def main(args):
    """Main training pipeline."""
    
    logger.info("="*80)
    logger.info("TIGuard Baseline Classifier Training")
    logger.info("="*80)
    logger.info("")
    
    # Setup paths
    data_dir = Path(__file__).parent.parent / "data" / "processed"
    models_dir = Path(__file__).parent.parent / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    
    train_path = data_dir / "train_clean.json"
    val_path = data_dir / "val_clean.json"
    test_path = data_dir / "test_clean.json"
    
    # Check files exist
    for path in [train_path, val_path, test_path]:
        if not path.exists():
            logger.error(f"File not found: {path}")
            logger.error("Run clean_data.py first!")
            return
    
    logger.info(f"Data directory: {data_dir}")
    logger.info(f"Models directory: {models_dir}")
    logger.info("")
    
    # Load data
    logger.info("STEP 1: Loading cleaned data")
    logger.info("-" * 60)
    train_texts, train_labels = load_split(train_path)
    val_texts, val_labels = load_split(val_path)
    test_texts, test_labels = load_split(test_path)
    logger.info("")
    
    # Generate embeddings
    logger.info("STEP 2: Generating embeddings")
    logger.info("-" * 60)
    logger.info("This converts text to 384-dimensional vectors using MiniLM...")
    
    embedder = EmbeddingExtractor()
    
    logger.info("Encoding training set...")
    train_embeddings = embedder.embed(train_texts, batch_size=32, show_progress_bar=True)
    logger.info(f"  Shape: {train_embeddings.shape}")
    
    logger.info("Encoding validation set...")
    val_embeddings = embedder.embed(val_texts, batch_size=32, show_progress_bar=True)
    logger.info(f"  Shape: {val_embeddings.shape}")
    
    logger.info("Encoding test set...")
    test_embeddings = embedder.embed(test_texts, batch_size=32, show_progress_bar=True)
    logger.info(f"  Shape: {test_embeddings.shape}")
    logger.info("")
    
    # Train classifier
    logger.info("STEP 3: Training Random Forest classifier")
    logger.info("-" * 60)
    
    classifier = MaliciousnessClassifier(
        n_estimators=100,
        max_depth=None,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )
    
    train_metrics = classifier.train(train_embeddings, train_labels)
    logger.info("")
    
    # Evaluate on validation set
    logger.info("STEP 4: Evaluating on validation set")
    logger.info("-" * 60)
    val_proba = classifier.predict_proba(val_embeddings)[:, 1]
    val_pred = classifier.predict(val_embeddings, threshold=0.5)
    val_metrics = compute_metrics(val_labels, val_pred, val_proba)
    print_metrics("Validation", val_metrics)
    
    # Evaluate on test set
    logger.info("STEP 5: Evaluating on test set")
    logger.info("-" * 60)
    test_proba = classifier.predict_proba(test_embeddings)[:, 1]
    test_pred = classifier.predict(test_embeddings, threshold=0.5)
    test_metrics = compute_metrics(test_labels, test_pred, test_proba)
    print_metrics("Test", test_metrics)
    
    # Save model
    logger.info("STEP 6: Saving model")
    logger.info("-" * 60)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_path = models_dir / f"baseline_rf_{timestamp}.pkl"
    classifier.save(model_path)
    
    # Also save as latest
    latest_path = models_dir / "baseline_rf_latest.pkl"
    classifier.save(latest_path)
    logger.info(f"Also saved as {latest_path.name}")
    logger.info("")
    
    # Save results
    logger.info("STEP 7: Saving results")
    logger.info("-" * 60)
    results = {
        "timestamp": timestamp,
        "model_type": "random_forest",
        "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
        "embedding_dim": embedder.get_embedding_dim(),
        "hyperparameters": {
            "n_estimators": 100,
            "max_depth": None,
            "class_weight": "balanced",
            "random_state": 42
        },
        "data": {
            "train_samples": len(train_labels),
            "val_samples": len(val_labels),
            "test_samples": len(test_labels)
        },
        "train_metrics": train_metrics,
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "model_path": str(model_path.relative_to(Path(__file__).parent.parent)),
    }
    
    save_results(models_dir, results)
    logger.info("")
    
    # Summary
    logger.info("="*80)
    logger.info("TRAINING COMPLETE!")
    logger.info("="*80)
    logger.info("")
    logger.info("Summary:")
    logger.info(f"  Test Accuracy: {test_metrics['accuracy']:.4f}")
    logger.info(f"  Test F1 Score: {test_metrics['f1']:.4f}")
    logger.info(f"  Test ROC-AUC:  {test_metrics['roc_auc']:.4f}")
    logger.info("")
    logger.info("Model saved:")
    logger.info(f"  {model_path}")
    logger.info(f"  {latest_path}")
    logger.info("")
    logger.info("Next steps:")
    logger.info("  1. Review results in models/training_results.json")
    logger.info("  2. Check for known limitations (see DATA_VERIFICATION_REPORT.md)")
    logger.info("  3. If results are acceptable, proceed to Milestone 4 (SHAP integration)")
    logger.info("")
    logger.info("Known limitations to document:")
    logger.info("  - Benign samples are template-generated, not real tool outputs")
    logger.info("  - Length bias: malicious samples are ~70% longer on average")
    logger.info("  - Keyword concentration: attack keywords more common in malicious")
    logger.info("")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train TIGuard baseline classifier")
    parser.add_argument(
        "--phase",
        type=str,
        default="baseline",
        choices=["baseline"],
        help="Training phase (currently only 'baseline' is implemented)"
    )
    
    args = parser.parse_args()
    
    try:
        main(args)
    except KeyboardInterrupt:
        logger.info("\n\nTraining interrupted by user")
        sys.exit(1)
    except Exception as e:
        logger.error(f"\n\nTraining failed: {e}", exc_info=True)
        sys.exit(1)
