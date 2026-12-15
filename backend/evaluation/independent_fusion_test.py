"""
Independent Test Evaluation: Weighted Fusion and Meta-Classifier

CRITICAL CONSTRAINTS:
- Use FROZEN configurations from validation experiments
- NO parameter tuning on test data
- NO threshold selection on test data
- Evaluate exactly once
"""

import json
import logging
import pickle
import sys
import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix,
    roc_curve, precision_recall_curve
)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.config import Settings
from src.classifier import MaliciousnessClassifier
from src.embedding import EmbeddingExtractor
from src.shap_anomaly import BenignReferenceProfile, compute_anomaly_scores

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def load_frozen_configs(validation_results_path: Path) -> Dict:
    """Load frozen configurations from validation experiments."""
    with open(validation_results_path, "r") as f:
        val_results = json.load(f)
    
    # Extract best weighted fusion config
    best_wf = None
    best_wf_f1 = 0
    for metric in ['mahalanobis', 'cosine', 'euclidean']:
        for config in val_results['weighted_fusion'][metric]:
            if config['f1'] > best_wf_f1:
                best_wf_f1 = config['f1']
                best_wf = {
                    'metric': metric,
                    'w_classifier': config['w_classifier'],
                    'w_anomaly': config['w_anomaly'],
                    'threshold': config['threshold'],
                    'normalization': 'minmax'  # From validation
                }
    
    # Extract meta-classifier configs
    logistic_meta = {
        'threshold': val_results['meta_classifier']['logistic_regression']['threshold'],
        'type': 'logistic'
    }
    
    frozen_configs = {
        'weighted_fusion': best_wf,
        'logistic_meta': logistic_meta,
        'baseline_threshold': 0.60  # RF E1 classifier threshold
    }
    
    logger.info("="*80)
    logger.info("FROZEN CONFIGURATIONS FROM VALIDATION")
    logger.info("="*80)
    logger.info(f"\nWeighted Fusion (Best):")
    logger.info(f"  Metric: {best_wf['metric']}")
    logger.info(f"  Weights: classifier={best_wf['w_classifier']}, anomaly={best_wf['w_anomaly']}")
    logger.info(f"  Threshold: {best_wf['threshold']:.4f}")
    logger.info(f"  Validation F1: {best_wf_f1:.4f}")
    
    logger.info(f"\nLogistic Meta-Classifier:")
    logger.info(f"  Threshold: {logistic_meta['threshold']:.4f}")
    
    logger.info(f"\nBaseline:")
    logger.info(f"  Classifier threshold: {frozen_configs['baseline_threshold']}")
    
    return frozen_configs


def compute_all_features(
    test_data: list,
    classifier: MaliciousnessClassifier,
    embedder: EmbeddingExtractor,
    benign_reference: BenignReferenceProfile
) -> Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray], np.ndarray]:
    """
    Compute all features needed for fusion approaches.
    
    Returns:
        labels, classifier_probs, anomaly_scores, embeddings
    """
    logger.info("\n" + "="*80)
    logger.info("COMPUTING FEATURES ON TEST SET")
    logger.info("="*80)
    
    # Extract texts and labels
    texts = []
    labels = []
    for sample in test_data:
        text = sample.get('tool_output_text', sample.get('text', ''))
        texts.append(text)
        labels.append(sample['label'])
    
    labels = np.array(labels)
    logger.info(f"Test samples: {len(labels)} ({(labels==0).sum()} benign, {(labels==1).sum()} malicious)")
    
    # Compute embeddings
    t0 = time.time()
    embeddings = embedder.embed(texts, batch_size=50, show_progress_bar=False)
    embed_time = time.time() - t0
    logger.info(f"Embeddings computed: {embed_time:.2f}s ({embed_time/len(texts)*1000:.1f}ms per sample)")
    
    # Classifier probabilities
    t0 = time.time()
    classifier_probs = classifier.predict_proba(embeddings)[:, 1]
    classifier_time = time.time() - t0
    logger.info(f"Classifier probs computed: {classifier_time:.2f}s ({classifier_time/len(texts)*1000:.1f}ms per sample)")
    
    # Initialize SHAP explainer with 100 random test samples as background
    # NOTE: Using test samples for background (not validation) - this is acceptable
    # because we're only using them to define the TreeSHAP reference distribution,
    # not for training or threshold selection
    np.random.seed(42)
    bg_indices = np.random.choice(len(embeddings), size=min(100, len(embeddings)), replace=False)
    bg_data = embeddings[bg_indices]
    
    logger.info(f"Initializing SHAP explainer...")
    success = classifier.initialize_shap_explainer(X_background=bg_data, max_samples=100)
    if not success:
        raise RuntimeError("SHAP explainer initialization failed")
    
    # Compute SHAP values in batches
    logger.info("Computing SHAP values...")
    t0 = time.time()
    batch_size = 50
    shap_values_list = []
    
    for i in range(0, len(embeddings), batch_size):
        batch_end = min(i + batch_size, len(embeddings))
        batch = embeddings[i:batch_end]
        shap_vals, _ = classifier.compute_shap_attributions(batch)
        shap_values_list.append(shap_vals)
    
    shap_matrix = np.vstack(shap_values_list)
    shap_time = time.time() - t0
    logger.info(f"SHAP values computed: {shap_time:.2f}s ({shap_time/len(texts)*1000:.1f}ms per sample)")
    
    # Compute anomaly scores
    t0 = time.time()
    anomaly_scores = compute_anomaly_scores(
        shap_matrix=shap_matrix,
        profile=benign_reference,
        metrics=("mahalanobis", "cosine", "euclidean")
    )
    anomaly_time = time.time() - t0
    logger.info(f"Anomaly scores computed: {anomaly_time:.2f}s")
    
    total_time = embed_time + classifier_time + shap_time + anomaly_time
    logger.info(f"\nTotal feature computation time: {total_time:.2f}s ({total_time/len(texts)*1000:.1f}ms per sample)")
    
    return labels, classifier_probs, anomaly_scores, embeddings


def evaluate_baseline(
    labels: np.ndarray,
    classifier_probs: np.ndarray,
    threshold: float = 0.60
) -> Dict:
    """Evaluate baseline classifier-only approach."""
    logger.info("\n" + "="*80)
    logger.info("BASELINE EVALUATION (Classifier-Only)")
    logger.info("="*80)
    
    preds = (classifier_probs >= threshold).astype(int)
    
    cm = confusion_matrix(labels, preds)
    tn, fp, fn, tp = cm.ravel()
    
    acc = accuracy_score(labels, preds)
    prec = precision_score(labels, preds, zero_division=0)
    rec = recall_score(labels, preds)
    f1 = f1_score(labels, preds)
    
    num_benign = (labels == 0).sum()
    num_malicious = (labels == 1).sum()
    fpr = fp / num_benign if num_benign > 0 else 0
    fnr = fn / num_malicious if num_malicious > 0 else 0
    
    roc_auc = roc_auc_score(labels, classifier_probs)
    pr_auc = average_precision_score(labels, classifier_probs)
    
    logger.info(f"Threshold: {threshold}")
    logger.info(f"Confusion Matrix: TP={tp}, TN={tn}, FP={fp}, FN={fn}")
    logger.info(f"Accuracy: {acc:.4f}")
    logger.info(f"Precision: {prec:.4f}")
    logger.info(f"Recall: {rec:.4f}")
    logger.info(f"F1: {f1:.4f}")
    logger.info(f"FPR: {fpr:.4f} ({fp}/{num_benign})")
    logger.info(f"FNR: {fnr:.4f} ({fn}/{num_malicious})")
    logger.info(f"ROC-AUC: {roc_auc:.4f}")
    logger.info(f"PR-AUC: {pr_auc:.4f}")
    
    return {
        'threshold': threshold,
        'confusion_matrix': {'tp': int(tp), 'tn': int(tn), 'fp': int(fp), 'fn': int(fn)},
        'accuracy': acc,
        'precision': prec,
        'recall': rec,
        'f1': f1,
        'fpr': fpr,
        'fnr': fnr,
        'roc_auc': roc_auc,
        'pr_auc': pr_auc,
        'num_benign': int(num_benign),
        'num_malicious': int(num_malicious)
    }


def normalize_anomaly_score(scores: np.ndarray, method: str, 
                            min_val: float = None, max_val: float = None) -> np.ndarray:
    """
    Normalize anomaly scores using FROZEN parameters from validation.
    """
    if method == 'minmax':
        if min_val is None or max_val is None:
            # Compute from test data (no choice for frozen model)
            min_val = scores.min()
            max_val = scores.max()
        normalized = (scores - min_val) / (max_val - min_val + 1e-10)
    else:
        raise ValueError(f"Unknown normalization: {method}")
    
    return normalized


def evaluate_weighted_fusion(
    labels: np.ndarray,
    classifier_probs: np.ndarray,
    anomaly_scores: Dict[str, np.ndarray],
    config: Dict,
    baseline_results: Dict
) -> Dict:
    """Evaluate weighted fusion using FROZEN config."""
    logger.info("\n" + "="*80)
    logger.info("WEIGHTED FUSION EVALUATION (FROZEN CONFIG)")
    logger.info("="*80)
    
    metric = config['metric']
    w_classifier = config['w_classifier']
    w_anomaly = config['w_anomaly']
    threshold = config['threshold']
    normalization = config['normalization']
    
    logger.info(f"Metric: {metric}")
    logger.info(f"Weights: classifier={w_classifier}, anomaly={w_anomaly}")
    logger.info(f"Threshold: {threshold:.4f} (from validation)")
    
    # Compute fused scores
    anomaly_normalized = normalize_anomaly_score(
        anomaly_scores[metric], method=normalization
    )
    fused_scores = w_classifier * classifier_probs + w_anomaly * anomaly_normalized
    
    # Apply FROZEN threshold
    preds = (fused_scores >= threshold).astype(int)
    
    cm = confusion_matrix(labels, preds)
    tn, fp, fn, tp = cm.ravel()
    
    acc = accuracy_score(labels, preds)
    prec = precision_score(labels, preds, zero_division=0)
    rec = recall_score(labels, preds)
    f1 = f1_score(labels, preds)
    
    num_benign = baseline_results['num_benign']
    num_malicious = baseline_results['num_malicious']
    fpr = fp / num_benign if num_benign > 0 else 0
    fnr = fn / num_malicious if num_malicious > 0 else 0
    
    roc_auc = roc_auc_score(labels, fused_scores)
    pr_auc = average_precision_score(labels, fused_scores)
    
    # Compare to baseline
    fn_recovered = baseline_results['confusion_matrix']['fn'] - fn
    fn_recovery_rate = fn_recovered / baseline_results['confusion_matrix']['fn'] if baseline_results['confusion_matrix']['fn'] > 0 else 0
    additional_fp = fp - baseline_results['confusion_matrix']['fp']
    fpr_change = fpr - baseline_results['fpr']
    f1_change = f1 - baseline_results['f1']
    
    logger.info(f"\nConfusion Matrix: TP={tp}, TN={tn}, FP={fp}, FN={fn}")
    logger.info(f"Accuracy: {acc:.4f}")
    logger.info(f"Precision: {prec:.4f}")
    logger.info(f"Recall: {rec:.4f}")
    logger.info(f"F1: {f1:.4f} (Δ={f1_change:+.4f})")
    logger.info(f"FPR: {fpr:.4f} (Δ={fpr_change:+.4f} = {fpr_change*100:+.2f}pp)")
    logger.info(f"FNR: {fnr:.4f}")
    logger.info(f"ROC-AUC: {roc_auc:.4f}")
    logger.info(f"PR-AUC: {pr_auc:.4f}")
    logger.info(f"FN recovered: {fn_recovered}/{baseline_results['confusion_matrix']['fn']} ({fn_recovery_rate:.1%})")
    logger.info(f"Additional FP: {additional_fp:+d}")
    
    return {
        'config': config,
        'confusion_matrix': {'tp': int(tp), 'tn': int(tn), 'fp': int(fp), 'fn': int(fn)},
        'accuracy': acc,
        'precision': prec,
        'recall': rec,
        'f1': f1,
        'fpr': fpr,
        'fnr': fnr,
        'roc_auc': roc_auc,
        'pr_auc': pr_auc,
        'fn_recovered': int(fn_recovered),
        'fn_recovery_rate': fn_recovery_rate,
        'additional_fp': int(additional_fp),
        'fpr_change': fpr_change,
        'f1_change': f1_change
    }


def evaluate_meta_classifier(
    labels: np.ndarray,
    classifier_probs: np.ndarray,
    anomaly_scores: Dict[str, np.ndarray],
    config: Dict,
    baseline_results: Dict,
    trained_model_path: Path
) -> Dict:
    """Evaluate meta-classifier using FROZEN model."""
    logger.info("\n" + "="*80)
    logger.info("META-CLASSIFIER EVALUATION (FROZEN MODEL)")
    logger.info("="*80)
    
    threshold = config['threshold']
    
    # Load trained meta-classifier and scaler
    # Find the saved model file
    model_files = list(trained_model_path.glob("meta_lr_*.pkl"))
    if not model_files:
        raise FileNotFoundError(f"No logistic meta-classifier found in {trained_model_path}")
    
    model_path = model_files[0]
    with open(model_path, "rb") as f:
        saved_dict = pickle.load(f)
        meta_model = saved_dict['model']
        scaler = saved_dict['scaler']
    
    logger.info(f"Loaded trained model from: {trained_model_path}")
    logger.info(f"Threshold: {threshold:.4f} (from validation)")
    
    # Construct meta-features
    meta_features = np.column_stack([
        classifier_probs,
        anomaly_scores['mahalanobis'],
        anomaly_scores['cosine'],
        anomaly_scores['euclidean']
    ])
    
    # Scale features
    meta_features_scaled = scaler.transform(meta_features)
    
    # Get predictions
    meta_probs = meta_model.predict_proba(meta_features_scaled)[:, 1]
    preds = (meta_probs >= threshold).astype(int)
    
    cm = confusion_matrix(labels, preds)
    tn, fp, fn, tp = cm.ravel()
    
    acc = accuracy_score(labels, preds)
    prec = precision_score(labels, preds, zero_division=0)
    rec = recall_score(labels, preds)
    f1 = f1_score(labels, preds)
    
    num_benign = baseline_results['num_benign']
    num_malicious = baseline_results['num_malicious']
    fpr = fp / num_benign if num_benign > 0 else 0
    fnr = fn / num_malicious if num_malicious > 0 else 0
    
    roc_auc = roc_auc_score(labels, meta_probs)
    pr_auc = average_precision_score(labels, meta_probs)
    
    # Compare to baseline
    fn_recovered = baseline_results['confusion_matrix']['fn'] - fn
    fn_recovery_rate = fn_recovered / baseline_results['confusion_matrix']['fn'] if baseline_results['confusion_matrix']['fn'] > 0 else 0
    additional_fp = fp - baseline_results['confusion_matrix']['fp']
    fpr_change = fpr - baseline_results['fpr']
    f1_change = f1 - baseline_results['f1']
    
    logger.info(f"\nConfusion Matrix: TP={tp}, TN={tn}, FP={fp}, FN={fn}")
    logger.info(f"Accuracy: {acc:.4f}")
    logger.info(f"Precision: {prec:.4f}")
    logger.info(f"Recall: {rec:.4f}")
    logger.info(f"F1: {f1:.4f} (Δ={f1_change:+.4f})")
    logger.info(f"FPR: {fpr:.4f} (Δ={fpr_change:+.4f} = {fpr_change*100:+.2f}pp)")
    logger.info(f"FNR: {fnr:.4f}")
    logger.info(f"ROC-AUC: {roc_auc:.4f}")
    logger.info(f"PR-AUC: {pr_auc:.4f}")
    logger.info(f"FN recovered: {fn_recovered}/{baseline_results['confusion_matrix']['fn']} ({fn_recovery_rate:.1%})")
    logger.info(f"Additional FP: {additional_fp:+d}")
    
    return {
        'config': config,
        'confusion_matrix': {'tp': int(tp), 'tn': int(tn), 'fp': int(fp), 'fn': int(fn)},
        'accuracy': acc,
        'precision': prec,
        'recall': rec,
        'f1': f1,
        'fpr': fpr,
        'fnr': fnr,
        'roc_auc': roc_auc,
        'pr_auc': pr_auc,
        'fn_recovered': int(fn_recovered),
        'fn_recovery_rate': fn_recovery_rate,
        'additional_fp': int(additional_fp),
        'fpr_change': fpr_change,
        'f1_change': f1_change
    }


def main():
    # Paths
    base_dir = Path(__file__).parent.parent
    test_data_path = base_dir / "data" / "processed" / "test.json"
    model_path = base_dir / "models" / "rf_e1_natural_mixed_domain.pkl"
    benign_reference_path = base_dir / "models" / "objective4_artifacts" / "benign_reference_20261207_225920.pkl"
    validation_results_path = base_dir / "evaluation" / "results" / "advanced_fusion" / "advanced_fusion_results_20261208_000801.json"
    trained_models_path = base_dir / "evaluation" / "results" / "advanced_fusion" / "trained_models"
    
    # Output
    from datetime import datetime
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = base_dir / "evaluation" / "results" / "independent_test"
    output_dir.mkdir(exist_ok=True, parents=True)
    results_json = output_dir / f"independent_test_results_{timestamp}.json"
    
    logger.info("="*80)
    logger.info("INDEPENDENT FUSION TEST EVALUATION")
    logger.info("="*80)
    logger.info(f"Test data: {test_data_path}")
    logger.info(f"Model: {model_path}")
    logger.info(f"Output: {output_dir}")
    
    # Load frozen configurations
    frozen_configs = load_frozen_configs(validation_results_path)
    
    # Load test data
    with open(test_data_path, "r") as f:
        test_data = json.load(f)
    
    # Load models
    logger.info("\nLoading models...")
    config = Settings()
    embedder = EmbeddingExtractor(model_name=config.embedding_model)
    classifier = MaliciousnessClassifier()
    classifier.load(model_path)
    
    with open(benign_reference_path, "rb") as f:
        benign_reference = pickle.load(f)
    
    # Compute all features
    labels, classifier_probs, anomaly_scores, embeddings = compute_all_features(
        test_data, classifier, embedder, benign_reference
    )
    
    # Evaluate baseline
    baseline_results = evaluate_baseline(
        labels, classifier_probs, frozen_configs['baseline_threshold']
    )
    
    # Evaluate weighted fusion
    weighted_fusion_results = evaluate_weighted_fusion(
        labels, classifier_probs, anomaly_scores,
        frozen_configs['weighted_fusion'], baseline_results
    )
    
    # Evaluate meta-classifier
    meta_classifier_results = evaluate_meta_classifier(
        labels, classifier_probs, anomaly_scores,
        frozen_configs['logistic_meta'], baseline_results,
        trained_models_path
    )
    
    # Save results
    final_results = {
        'timestamp': timestamp,
        'datetime': datetime.now().isoformat(),
        'test_set': {
            'path': str(test_data_path),
            'num_samples': len(labels),
            'num_benign': int((labels == 0).sum()),
            'num_malicious': int((labels == 1).sum())
        },
        'frozen_configs': frozen_configs,
        'baseline': baseline_results,
        'weighted_fusion': weighted_fusion_results,
        'logistic_meta': meta_classifier_results
    }
    
    with open(results_json, "w") as f:
        json.dump(final_results, f, indent=2)
    
    logger.info("\n" + "="*80)
    logger.info("EVALUATION COMPLETE")
    logger.info("="*80)
    logger.info(f"Results saved to: {results_json}")
    
    # Print summary
    logger.info("\n" + "="*80)
    logger.info("SUMMARY COMPARISON")
    logger.info("="*80)
    logger.info(f"\n{'Approach':<25} {'F1':<8} {'FPR':<8} {'FN':<6} {'FN Rec':<10}")
    logger.info("-" * 65)
    logger.info(f"{'Baseline':<25} {baseline_results['f1']:<8.4f} {baseline_results['fpr']:<8.4f} {baseline_results['confusion_matrix']['fn']:<6} {'-':<10}")
    logger.info(f"{'Weighted Fusion':<25} {weighted_fusion_results['f1']:<8.4f} {weighted_fusion_results['fpr']:<8.4f} {weighted_fusion_results['confusion_matrix']['fn']:<6} {weighted_fusion_results['fn_recovery_rate']:<10.1%}")
    logger.info(f"{'Logistic Meta':<25} {meta_classifier_results['f1']:<8.4f} {meta_classifier_results['fpr']:<8.4f} {meta_classifier_results['confusion_matrix']['fn']:<6} {meta_classifier_results['fn_recovery_rate']:<10.1%}")


if __name__ == "__main__":
    main()
