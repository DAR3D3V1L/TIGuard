"""
Compute Validation Set Anomaly Scores (Objective 4, Phase 2)

Purpose:
    Compute anomaly scores for all validation samples using three distance metrics:
    - Euclidean distance to benign reference centroid
    - Cosine distance (angular difference)
    - Mahalanobis distance (accounting for correlations)
    
    Then analyze:
    - Benign vs malicious separation (Cohen's d, ROC-AUC, t-test)
    - Classifier outcomes (TP, TN, FP, FN)
    - Metric comparison to select best approach
    - Threshold selection (FPR = 1%, 5%, 10%)

Usage:
    python backend/evaluation/compute_validation_anomaly_scores.py
"""

import json
import logging
import pickle
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
from sklearn.metrics import roc_auc_score, roc_curve, precision_recall_curve, auc, confusion_matrix
from tqdm import tqdm

# Add backend to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from app.config import Settings
from src.classifier import MaliciousnessClassifier
from src.embedding import EmbeddingExtractor
from src.shap_anomaly import BenignReferenceProfile, compute_anomaly_scores

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def load_validation_data(val_path: Path) -> Tuple[List[Dict], List[str], List[int]]:
    """Load validation data."""
    logger.info(f"Loading validation data from {val_path}")
    with open(val_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    
    texts = []
    labels = []
    for sample in data:
        text = sample.get("tool_output_text", sample.get("text", ""))
        texts.append(text)
        labels.append(sample["label"])
    
    logger.info(f"Loaded {len(data)} samples: {sum(1 for l in labels if l == 0)} benign, {sum(labels)} malicious")
    return data, texts, labels


def compute_classifier_predictions(
    embeddings: np.ndarray,
    classifier: MaliciousnessClassifier,
    threshold: float = 0.6
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute classifier predictions.
    
    Returns:
        probas: (n_samples,) - malicious class probability
        verdicts: (n_samples,) - binary predictions (0=benign, 1=malicious)
    """
    probas_full = classifier.predict_proba(embeddings)
    probas = probas_full[:, 1]  # Malicious class
    verdicts = (probas >= threshold).astype(int)
    return probas, verdicts


def classify_outcomes(labels: np.ndarray, verdicts: np.ndarray) -> Dict[str, np.ndarray]:
    """
    Classify samples by outcome (TP, TN, FP, FN).
    
    Returns:
        Dictionary with 'tp_idx', 'tn_idx', 'fp_idx', 'fn_idx' as boolean masks
    """
    tp_idx = (labels == 1) & (verdicts == 1)
    tn_idx = (labels == 0) & (verdicts == 0)
    fp_idx = (labels == 0) & (verdicts == 1)
    fn_idx = (labels == 1) & (verdicts == 0)
    
    return {
        "tp_idx": tp_idx,
        "tn_idx": tn_idx,
        "fp_idx": fp_idx,
        "fn_idx": fn_idx,
        "tp_count": int(tp_idx.sum()),
        "tn_count": int(tn_idx.sum()),
        "fp_count": int(fp_idx.sum()),
        "fn_count": int(fn_idx.sum()),
    }


def compute_separation_metrics(
    scores_benign: np.ndarray,
    scores_malicious: np.ndarray,
    metric_name: str
) -> Dict:
    """
    Compute separation statistics for a given anomaly metric.
    
    Returns:
        Dictionary with Cohen's d, ROC-AUC, t-test p-value, means, stds
    """
    # Basic statistics
    mean_b = float(np.mean(scores_benign))
    std_b = float(np.std(scores_benign, ddof=1))
    mean_m = float(np.mean(scores_malicious))
    std_m = float(np.std(scores_malicious, ddof=1))
    
    # Cohen's d (pooled std)
    n_b = len(scores_benign)
    n_m = len(scores_malicious)
    pooled_std = np.sqrt(((n_b - 1) * std_b**2 + (n_m - 1) * std_m**2) / (n_b + n_m - 2))
    cohens_d = (mean_m - mean_b) / pooled_std if pooled_std > 0 else 0.0
    
    # T-test
    t_stat, p_value = stats.ttest_ind(scores_malicious, scores_benign)
    
    # ROC-AUC (higher anomaly score → predicts malicious)
    labels = np.concatenate([np.zeros(n_b), np.ones(n_m)])
    all_scores = np.concatenate([scores_benign, scores_malicious])
    roc_auc = float(roc_auc_score(labels, all_scores))
    
    # Precision-Recall AUC
    precision, recall, _ = precision_recall_curve(labels, all_scores)
    pr_auc = float(auc(recall, precision))
    
    return {
        "metric_name": metric_name,
        "benign_mean": mean_b,
        "benign_std": std_b,
        "benign_median": float(np.median(scores_benign)),
        "malicious_mean": mean_m,
        "malicious_std": std_m,
        "malicious_median": float(np.median(scores_malicious)),
        "cohens_d": float(cohens_d),
        "mean_gap": mean_m - mean_b,
        "t_statistic": float(t_stat),
        "p_value": float(p_value),
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "n_benign": n_b,
        "n_malicious": n_m,
    }


def find_threshold_at_fpr(
    scores: np.ndarray,
    labels: np.ndarray,
    target_fpr: float = 0.05
) -> Dict:
    """
    Find anomaly score threshold that achieves target FPR on validation set.
    """
    fpr, tpr, thresholds = roc_curve(labels, scores)
    
    # Find threshold closest to target FPR
    idx = np.searchsorted(fpr, target_fpr, side="right") - 1
    idx = max(idx, 0)
    
    chosen_threshold = float(thresholds[idx]) if idx < len(thresholds) else float(thresholds[-1])
    achieved_fpr = float(fpr[idx])
    achieved_tpr = float(tpr[idx])
    
    # Compute confusion matrix at this threshold
    preds = (scores >= chosen_threshold).astype(int)
    cm = confusion_matrix(labels, preds)
    tn, fp, fn, tp = cm.ravel()
    
    # Metrics
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    
    return {
        "target_fpr": target_fpr,
        "threshold": chosen_threshold,
        "achieved_fpr": achieved_fpr,
        "achieved_tpr": achieved_tpr,
        "tp": int(tp),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
    }


def plot_roc_curves(
    all_scores: Dict[str, np.ndarray],
    labels: np.ndarray,
    output_dir: Path
):
    """Plot ROC curves for all metrics."""
    plt.figure(figsize=(10, 8))
    
    for metric_name, scores in all_scores.items():
        fpr, tpr, _ = roc_curve(labels, scores)
        auc_score = roc_auc_score(labels, scores)
        plt.plot(fpr, tpr, label=f"{metric_name} (AUC={auc_score:.3f})", linewidth=2)
    
    plt.plot([0, 1], [0, 1], 'k--', label='Random', linewidth=1)
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title('ROC Curves: Anomaly Detection Metrics', fontsize=14, fontweight='bold')
    plt.legend(loc='lower right', fontsize=10)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    
    output_path = output_dir / "roc_curves.png"
    plt.savefig(output_path, dpi=150)
    plt.close()
    logger.info(f"Saved ROC curves to {output_path}")


def plot_score_distributions(
    all_scores: Dict[str, np.ndarray],
    labels: np.ndarray,
    output_dir: Path
):
    """Plot score distributions for benign vs malicious."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    for idx, (metric_name, scores) in enumerate(all_scores.items()):
        ax = axes[idx]
        
        benign_scores = scores[labels == 0]
        malicious_scores = scores[labels == 1]
        
        ax.hist(benign_scores, bins=50, alpha=0.6, label='Benign', color='green', density=True)
        ax.hist(malicious_scores, bins=50, alpha=0.6, label='Malicious', color='red', density=True)
        
        ax.axvline(np.mean(benign_scores), color='darkgreen', linestyle='--', linewidth=2, label=f'Benign mean')
        ax.axvline(np.mean(malicious_scores), color='darkred', linestyle='--', linewidth=2, label=f'Malicious mean')
        
        ax.set_xlabel(f'{metric_name} Score', fontsize=11)
        ax.set_ylabel('Density', fontsize=11)
        ax.set_title(f'{metric_name} Distribution', fontsize=12, fontweight='bold')
        ax.legend(fontsize=9)
        ax.grid(alpha=0.3)
    
    plt.tight_layout()
    output_path = output_dir / "score_distributions.png"
    plt.savefig(output_path, dpi=150)
    plt.close()
    logger.info(f"Saved score distributions to {output_path}")


def plot_outcome_boxplots(
    all_scores: Dict[str, np.ndarray],
    outcomes: Dict[str, np.ndarray],
    output_dir: Path
):
    """Plot boxplots of anomaly scores by outcome (TP, TN, FP, FN)."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    outcome_labels = ['TP', 'TN', 'FP', 'FN']
    outcome_keys = ['tp_idx', 'tn_idx', 'fp_idx', 'fn_idx']
    
    for idx, (metric_name, scores) in enumerate(all_scores.items()):
        ax = axes[idx]
        
        data_by_outcome = []
        labels_with_counts = []
        for label, key in zip(outcome_labels, outcome_keys):
            outcome_scores = scores[outcomes[key]]
            if len(outcome_scores) > 0:
                data_by_outcome.append(outcome_scores)
                labels_with_counts.append(f"{label}\n(n={len(outcome_scores)})")
        
        bp = ax.boxplot(data_by_outcome, tick_labels=labels_with_counts, patch_artist=True)
        
        # Color boxes
        colors = ['lightgreen', 'lightblue', 'orange', 'pink']
        for patch, color in zip(bp['boxes'], colors[:len(data_by_outcome)]):
            patch.set_facecolor(color)
        
        ax.set_ylabel(f'{metric_name} Score', fontsize=11)
        ax.set_title(f'{metric_name} by Outcome', fontsize=12, fontweight='bold')
        ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    output_path = output_dir / "outcome_boxplots.png"
    plt.savefig(output_path, dpi=150)
    plt.close()
    logger.info(f"Saved outcome boxplots to {output_path}")


def main():
    # Paths
    base_dir = Path(__file__).parent.parent
    val_path = base_dir / "data" / "processed" / "val.json"
    model_path = base_dir / "models" / "rf_e1_natural_mixed_domain.pkl"
    reference_dir = base_dir / "models" / "objective4_artifacts"
    
    # Find most recent benign reference
    reference_files = sorted(reference_dir.glob("benign_reference_*.pkl"))
    if not reference_files:
        raise FileNotFoundError(f"No benign reference found in {reference_dir}")
    reference_pkl = reference_files[-1]  # Most recent
    
    # Output paths
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = base_dir / "evaluation" / "results" / "objective4_validation"
    output_dir.mkdir(exist_ok=True, parents=True)
    
    results_json = output_dir / f"validation_scores_{timestamp}.json"
    
    logger.info("="*80)
    logger.info("Research Objective 4, Phase 2: Validation Anomaly Scoring")
    logger.info("="*80)
    logger.info(f"Model: {model_path}")
    logger.info(f"Benign reference: {reference_pkl}")
    logger.info(f"Validation data: {val_path}")
    logger.info(f"Output directory: {output_dir}")
    
    # Load benign reference
    logger.info(f"Loading benign reference profile...")
    with open(reference_pkl, "rb") as f:
        profile = pickle.load(f)
    logger.info(f"Profile: {profile.num_samples} samples, mean magnitude={np.abs(profile.mean).sum():.6f}")
    
    # Load validation data
    val_data, val_texts, val_labels = load_validation_data(val_path)
    val_labels = np.array(val_labels)
    
    # Initialize models
    logger.info("Loading embedding model and classifier...")
    config = Settings()
    embedder = EmbeddingExtractor(model_name=config.embedding_model)
    classifier = MaliciousnessClassifier()
    classifier.load(model_path)
    
    # Extract embeddings
    logger.info("Extracting embeddings for validation set...")
    val_embeddings = embedder.embed(val_texts, batch_size=50, show_progress_bar=True)
    logger.info(f"Embeddings shape: {val_embeddings.shape}")
    
    # Compute classifier predictions
    logger.info("Computing classifier predictions...")
    val_probas, val_verdicts = compute_classifier_predictions(val_embeddings, classifier, threshold=0.6)
    
    # Classify outcomes
    outcomes = classify_outcomes(val_labels, val_verdicts)
    logger.info(f"Classifier outcomes: TP={outcomes['tp_count']}, TN={outcomes['tn_count']}, "
                f"FP={outcomes['fp_count']}, FN={outcomes['fn_count']}")
    
    # Initialize SHAP explainer
    logger.info("Initializing SHAP explainer with background sample...")
    background_sample = val_embeddings[:100]
    success = classifier.initialize_shap_explainer(X_background=background_sample, max_samples=100)
    if not success:
        raise RuntimeError("Failed to initialize SHAP explainer")
    
    # Compute SHAP values
    logger.info("Computing SHAP values for validation set...")
    all_shap = []
    batch_size = 50
    for i in tqdm(range(0, len(val_embeddings), batch_size), desc="SHAP computation"):
        batch_emb = val_embeddings[i:i+batch_size]
        shap_vals, _ = classifier.compute_shap_attributions(batch_emb)
        all_shap.append(shap_vals)
    val_shap = np.vstack(all_shap)
    logger.info(f"SHAP matrix shape: {val_shap.shape}")
    
    # Compute anomaly scores
    logger.info("Computing anomaly scores (3 metrics)...")
    anomaly_scores = compute_anomaly_scores(
        val_shap,
        profile,
        metrics=("euclidean", "cosine", "mahalanobis")
    )
    
    for metric_name, scores in anomaly_scores.items():
        logger.info(f"{metric_name}: mean={np.mean(scores):.6f}, std={np.std(scores):.6f}")
    
    # Analyze separation for each metric
    logger.info("\n" + "="*80)
    logger.info("METRIC COMPARISON: Benign vs Malicious Separation")
    logger.info("="*80)
    
    separation_results = {}
    for metric_name, scores in anomaly_scores.items():
        benign_scores = scores[val_labels == 0]
        malicious_scores = scores[val_labels == 1]
        
        sep = compute_separation_metrics(benign_scores, malicious_scores, metric_name)
        separation_results[metric_name] = sep
        
        logger.info(f"\n{metric_name.upper()}:")
        logger.info(f"  Benign:    mean={sep['benign_mean']:.6f}, std={sep['benign_std']:.6f}, median={sep['benign_median']:.6f}")
        logger.info(f"  Malicious: mean={sep['malicious_mean']:.6f}, std={sep['malicious_std']:.6f}, median={sep['malicious_median']:.6f}")
        logger.info(f"  Cohen's d: {sep['cohens_d']:.4f}")
        logger.info(f"  ROC-AUC:   {sep['roc_auc']:.4f}")
        logger.info(f"  PR-AUC:    {sep['pr_auc']:.4f}")
        logger.info(f"  t-test:    t={sep['t_statistic']:.4f}, p={sep['p_value']:.4e}")
    
    # Find best metric by ROC-AUC
    best_metric = max(separation_results.items(), key=lambda x: x[1]['roc_auc'])
    logger.info(f"\n[OK] Best metric by ROC-AUC: {best_metric[0].upper()} (AUC={best_metric[1]['roc_auc']:.4f})")
    
    # Threshold selection for best metric
    logger.info("\n" + "="*80)
    logger.info(f"THRESHOLD SELECTION: {best_metric[0].upper()}")
    logger.info("="*80)
    
    best_scores = anomaly_scores[best_metric[0]]
    threshold_results = {}
    for target_fpr in [0.01, 0.05, 0.10]:
        thresh_info = find_threshold_at_fpr(best_scores, val_labels, target_fpr=target_fpr)
        threshold_results[f"fpr_{int(target_fpr*100)}"] = thresh_info
        
        logger.info(f"\nTarget FPR={target_fpr:.0%}:")
        logger.info(f"  Threshold: {thresh_info['threshold']:.6f}")
        logger.info(f"  Achieved FPR: {thresh_info['achieved_fpr']:.4f}")
        logger.info(f"  Achieved TPR (Recall): {thresh_info['achieved_tpr']:.4f}")
        logger.info(f"  Precision: {thresh_info['precision']:.4f}")
        logger.info(f"  F1: {thresh_info['f1']:.4f}")
        logger.info(f"  Confusion: TP={thresh_info['tp']}, TN={thresh_info['tn']}, FP={thresh_info['fp']}, FN={thresh_info['fn']}")
    
    # Generate plots
    logger.info("\n" + "="*80)
    logger.info("GENERATING VISUALIZATIONS")
    logger.info("="*80)
    
    plot_roc_curves(anomaly_scores, val_labels, output_dir)
    plot_score_distributions(anomaly_scores, val_labels, output_dir)
    plot_outcome_boxplots(anomaly_scores, outcomes, output_dir)
    
    # Save results
    logger.info("\n" + "="*80)
    logger.info("SAVING RESULTS")
    logger.info("="*80)
    
    results = {
        "timestamp": timestamp,
        "datetime": datetime.now().isoformat(),
        "metadata": {
            "model": str(model_path),
            "benign_reference": str(reference_pkl),
            "validation_data": str(val_path),
            "num_validation_samples": len(val_labels),
            "num_benign": int((val_labels == 0).sum()),
            "num_malicious": int((val_labels == 1).sum()),
            "classifier_threshold": 0.6,
        },
        "classifier_performance": {
            "tp": outcomes['tp_count'],
            "tn": outcomes['tn_count'],
            "fp": outcomes['fp_count'],
            "fn": outcomes['fn_count'],
            "accuracy": float((outcomes['tp_count'] + outcomes['tn_count']) / len(val_labels)),
            "precision": float(outcomes['tp_count'] / (outcomes['tp_count'] + outcomes['fp_count'])) if (outcomes['tp_count'] + outcomes['fp_count']) > 0 else 0.0,
            "recall": float(outcomes['tp_count'] / (outcomes['tp_count'] + outcomes['fn_count'])) if (outcomes['tp_count'] + outcomes['fn_count']) > 0 else 0.0,
            "fpr": float(outcomes['fp_count'] / (outcomes['fp_count'] + outcomes['tn_count'])) if (outcomes['fp_count'] + outcomes['tn_count']) > 0 else 0.0,
        },
        "anomaly_metrics": {
            metric: {
                "separation": sep,
                "scores_benign": anomaly_scores[metric][val_labels == 0].tolist(),
                "scores_malicious": anomaly_scores[metric][val_labels == 1].tolist(),
            }
            for metric, sep in separation_results.items()
        },
        "best_metric": {
            "name": best_metric[0],
            "roc_auc": best_metric[1]['roc_auc'],
            "cohens_d": best_metric[1]['cohens_d'],
            "p_value": best_metric[1]['p_value'],
        },
        "threshold_selection": threshold_results,
        "outcome_scores": {
            "tp": {metric: anomaly_scores[metric][outcomes['tp_idx']].tolist() for metric in anomaly_scores},
            "tn": {metric: anomaly_scores[metric][outcomes['tn_idx']].tolist() for metric in anomaly_scores},
            "fp": {metric: anomaly_scores[metric][outcomes['fp_idx']].tolist() for metric in anomaly_scores},
            "fn": {metric: anomaly_scores[metric][outcomes['fn_idx']].tolist() for metric in anomaly_scores},
        },
    }
    
    logger.info(f"Saving results to {results_json}")
    with open(results_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    
    logger.info("="*80)
    logger.info("PHASE 2 COMPLETE")
    logger.info("="*80)
    logger.info(f"Results saved: {results_json}")
    logger.info(f"Visualizations: {output_dir}")
    logger.info(f"\nBest metric: {best_metric[0].upper()}")
    logger.info(f"  ROC-AUC: {best_metric[1]['roc_auc']:.4f}")
    logger.info(f"  Cohen's d: {best_metric[1]['cohens_d']:.4f}")
    logger.info(f"  Significance: p={best_metric[1]['p_value']:.4e}")
    logger.info("\nReady for Phase 3: Complementarity Experiment")
    logger.info("="*80)


if __name__ == "__main__":
    main()
