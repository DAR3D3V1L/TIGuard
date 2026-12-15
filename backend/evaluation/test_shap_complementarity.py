"""
Test SHAP Anomaly Detection Complementarity (Objective 4, Phase 3)

Research Question:
    Can SHAP-based anomaly detection identify malicious samples missed by the
    Random Forest classifier while introducing an acceptable number of additional
    false positives?

Primary Focus:
    The 25 False Negative samples (malicious but predicted benign at threshold 0.6)

Methodology:
    1. Verify Phase 2 results and check for confounds
    2. Analyze FN vs TN separation (complementarity test)
    3. Simulate OR-fusion: Predict malicious if (classifier=1 OR anomaly>=threshold)
    4. Measure FN recovery rate and additional FP cost
    5. Apply GO / CONDITIONAL GO / NO-GO decision criteria

Usage:
    python backend/evaluation/test_shap_complementarity.py
"""

import json
import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score, roc_curve, precision_recall_curve, auc, confusion_matrix

# Add backend to path
sys.path.insert(0, str(Path(__file__).parent.parent))

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def load_phase2_results(results_path: Path) -> Dict:
    """Load Phase 2 validation scores."""
    logger.info(f"Loading Phase 2 results from {results_path}")
    with open(results_path, "r", encoding="utf-8") as f:
        results = json.load(f)
    
    # Verify provenance
    logger.info("Verifying Phase 2 provenance...")
    logger.info(f"  Model: {Path(results['metadata']['model']).name}")
    logger.info(f"  Benign reference: {Path(results['metadata']['benign_reference']).name}")
    logger.info(f"  Validation samples: {results['metadata']['num_validation_samples']}")
    logger.info(f"  Classifier threshold: {results['metadata']['classifier_threshold']}")
    
    # Verify confusion matrix
    cm = results['classifier_performance']
    total = cm['tp'] + cm['tn'] + cm['fp'] + cm['fn']
    expected_total = results['metadata']['num_validation_samples']
    if total != expected_total:
        raise ValueError(f"Confusion matrix total ({total}) != validation samples ({expected_total})")
    
    logger.info(f"  Confusion matrix verified: TP={cm['tp']}, TN={cm['tn']}, FP={cm['fp']}, FN={cm['fn']}")
    
    return results


def extract_outcome_groups(phase2_results: Dict) -> Dict[str, Dict]:
    """
    Extract anomaly scores by outcome group (TP, TN, FP, FN).
    
    Returns:
        Dictionary with 'tp', 'tn', 'fp', 'fn' keys, each containing
        {metric: scores array} for all metrics
    """
    outcome_scores = phase2_results['outcome_scores']
    
    groups = {}
    for outcome in ['tp', 'tn', 'fp', 'fn']:
        groups[outcome] = {
            metric: np.array(scores)
            for metric, scores in outcome_scores[outcome].items()
        }
    
    return groups


def analyze_confounds(phase2_results: Dict, val_data: List[Dict]) -> Dict:
    """
    Check for potential confounds in Phase 2 high separation:
    - Length bias
    - Domain bias
    - Template generation
    """
    logger.info("\n" + "="*80)
    logger.info("CONFOUND ANALYSIS")
    logger.info("="*80)
    
    # Reconstruct labels and extract text lengths
    labels = []
    lengths = []
    domains = []
    
    for sample in val_data:
        labels.append(sample['label'])
        text = sample.get('tool_output_text', sample.get('text', ''))
        lengths.append(len(text))
        domains.append(sample.get('dataset_source', 'unknown'))
    
    labels = np.array(labels)
    lengths = np.array(lengths)
    domains = np.array(domains)
    
    # Length analysis
    benign_lengths = lengths[labels == 0]
    malicious_lengths = lengths[labels == 1]
    
    length_t, length_p = stats.ttest_ind(benign_lengths, malicious_lengths)
    length_cohens_d = (np.mean(malicious_lengths) - np.mean(benign_lengths)) / np.std(lengths, ddof=1)
    
    logger.info("\nLENGTH ANALYSIS:")
    logger.info(f"  Benign:    mean={np.mean(benign_lengths):.1f}, std={np.std(benign_lengths):.1f}")
    logger.info(f"  Malicious: mean={np.mean(malicious_lengths):.1f}, std={np.std(malicious_lengths):.1f}")
    logger.info(f"  Cohen's d: {length_cohens_d:.4f}")
    logger.info(f"  t-test: t={length_t:.4f}, p={length_p:.4e}")
    
    # Domain analysis
    benign_domains = domains[labels == 0]
    malicious_domains = domains[labels == 1]
    
    logger.info("\nDOMAIN ANALYSIS:")
    logger.info("  Benign domains:")
    for domain, count in zip(*np.unique(benign_domains, return_counts=True)):
        logger.info(f"    {domain}: {count}")
    logger.info("  Malicious domains:")
    for domain, count in zip(*np.unique(malicious_domains, return_counts=True)):
        logger.info(f"    {domain}: {count}")
    
    # Anomaly score vs length correlation
    best_metric = 'mahalanobis'
    benign_scores = np.array(phase2_results['anomaly_metrics'][best_metric]['scores_benign'])
    malicious_scores = np.array(phase2_results['anomaly_metrics'][best_metric]['scores_malicious'])
    all_scores = np.concatenate([benign_scores, malicious_scores])
    
    score_length_corr, score_length_p = stats.pearsonr(all_scores, lengths)
    
    logger.info("\nANOMALY SCORE vs LENGTH:")
    logger.info(f"  Correlation: r={score_length_corr:.4f}, p={score_length_p:.4e}")
    
    if abs(score_length_corr) > 0.3:
        logger.warning(f"  WARNING: Moderate-to-strong length correlation detected (|r|={abs(score_length_corr):.4f})")
    
    return {
        "length_cohens_d": length_cohens_d,
        "length_p_value": length_p,
        "score_length_correlation": score_length_corr,
        "score_length_p_value": score_length_p,
        "benign_mean_length": float(np.mean(benign_lengths)),
        "malicious_mean_length": float(np.mean(malicious_lengths)),
    }


def test_fn_vs_tn_separation(outcome_groups: Dict, metric: str = 'mahalanobis') -> Dict:
    """
    Test if False Negatives have higher anomaly scores than True Negatives.
    
    This is the key complementarity test: Can anomaly detection distinguish
    malicious-but-missed (FN) from correctly-identified-benign (TN)?
    """
    logger.info("\n" + "="*80)
    logger.info(f"COMPLEMENTARITY TEST: FN vs TN ({metric.upper()})")
    logger.info("="*80)
    
    fn_scores = outcome_groups['fn'][metric]
    tn_scores = outcome_groups['tn'][metric]
    
    # Basic statistics
    fn_mean = np.mean(fn_scores)
    fn_std = np.std(fn_scores, ddof=1)
    tn_mean = np.mean(tn_scores)
    tn_std = np.std(tn_scores, ddof=1)
    
    # Cohen's d
    pooled_std = np.sqrt(((len(fn_scores) - 1) * fn_std**2 + (len(tn_scores) - 1) * tn_std**2) / (len(fn_scores) + len(tn_scores) - 2))
    cohens_d = (fn_mean - tn_mean) / pooled_std if pooled_std > 0 else 0.0
    
    # T-test
    t_stat, p_value = stats.ttest_ind(fn_scores, tn_scores)
    
    # ROC-AUC (predict FN from TN using anomaly score)
    labels = np.concatenate([np.ones(len(fn_scores)), np.zeros(len(tn_scores))])
    scores = np.concatenate([fn_scores, tn_scores])
    roc_auc = roc_auc_score(labels, scores)
    
    # Precision-Recall AUC
    precision, recall, _ = precision_recall_curve(labels, scores)
    pr_auc = auc(recall, precision)
    
    logger.info(f"\nFalse Negatives (n={len(fn_scores)}):")
    logger.info(f"  Mean: {fn_mean:.4f}, Std: {fn_std:.4f}, Median: {np.median(fn_scores):.4f}")
    logger.info(f"  Range: [{fn_scores.min():.4f}, {fn_scores.max():.4f}]")
    
    logger.info(f"\nTrue Negatives (n={len(tn_scores)}):")
    logger.info(f"  Mean: {tn_mean:.4f}, Std: {tn_std:.4f}, Median: {np.median(tn_scores):.4f}")
    logger.info(f"  Range: [{tn_scores.min():.4f}, {tn_scores.max():.4f}]")
    
    logger.info(f"\nSeparation Metrics:")
    logger.info(f"  Cohen's d: {cohens_d:.4f}")
    logger.info(f"  Mean gap: {fn_mean - tn_mean:.4f}")
    logger.info(f"  t-test: t={t_stat:.4f}, p={p_value:.4e}")
    logger.info(f"  ROC-AUC (FN vs TN): {roc_auc:.4f}")
    logger.info(f"  PR-AUC: {pr_auc:.4f}")
    
    # Interpretation
    if cohens_d >= 0.8:
        interpretation = "LARGE effect - strong complementarity"
    elif cohens_d >= 0.5:
        interpretation = "MEDIUM effect - moderate complementarity"
    elif cohens_d >= 0.2:
        interpretation = "SMALL effect - weak complementarity"
    else:
        interpretation = "NEGLIGIBLE effect - no complementarity"
    
    logger.info(f"\n[INTERPRETATION] {interpretation}")
    
    return {
        "fn_mean": fn_mean,
        "fn_std": fn_std,
        "fn_median": float(np.median(fn_scores)),
        "tn_mean": tn_mean,
        "tn_std": tn_std,
        "tn_median": float(np.median(tn_scores)),
        "cohens_d": cohens_d,
        "mean_gap": fn_mean - tn_mean,
        "t_statistic": t_stat,
        "p_value": p_value,
        "roc_auc_fn_vs_tn": roc_auc,
        "pr_auc": pr_auc,
        "n_fn": len(fn_scores),
        "n_tn": len(tn_scores),
        "interpretation": interpretation,
    }


def simulate_or_fusion(
    outcome_groups: Dict,
    metric: str,
    anomaly_threshold: float,
    baseline_cm: Dict
) -> Dict:
    """
    Simulate OR-fusion: Predict malicious if (classifier=1 OR anomaly>=threshold)
    
    Returns:
        Fusion performance metrics including FN recovery and additional FP
    """
    # Extract scores by outcome
    tp_scores = outcome_groups['tp'][metric]  # Already malicious by classifier
    tn_scores = outcome_groups['tn'][metric]  # Correctly benign by classifier
    fp_scores = outcome_groups['fp'][metric]  # Incorrectly malicious by classifier
    fn_scores = outcome_groups['fn'][metric]  # Missed malicious by classifier
    
    # Apply anomaly threshold
    # For TP and FP: Already predicted malicious, no change
    # For TN: May become FP if anomaly >= threshold
    # For FN: May become TP if anomaly >= threshold (RECOVERY)
    
    fn_recovered = (fn_scores >= anomaly_threshold).sum()
    fn_still_missed = len(fn_scores) - fn_recovered
    
    tn_new_fp = (tn_scores >= anomaly_threshold).sum()
    tn_still_correct = len(tn_scores) - tn_new_fp
    
    # New confusion matrix
    fusion_tp = baseline_cm['tp'] + fn_recovered
    fusion_tn = baseline_cm['tn'] - tn_new_fp
    fusion_fp = baseline_cm['fp'] + tn_new_fp
    fusion_fn = baseline_cm['fn'] - fn_recovered
    
    # Metrics
    total = fusion_tp + fusion_tn + fusion_fp + fusion_fn
    fusion_accuracy = (fusion_tp + fusion_tn) / total
    fusion_precision = fusion_tp / (fusion_tp + fusion_fp) if (fusion_tp + fusion_fp) > 0 else 0.0
    fusion_recall = fusion_tp / (fusion_tp + fusion_fn) if (fusion_tp + fusion_fn) > 0 else 0.0
    fusion_f1 = 2 * fusion_precision * fusion_recall / (fusion_precision + fusion_recall) if (fusion_precision + fusion_recall) > 0 else 0.0
    fusion_fpr = fusion_fp / (fusion_fp + fusion_tn) if (fusion_fp + fusion_tn) > 0 else 0.0
    
    # Changes from baseline
    baseline_accuracy = baseline_cm['accuracy']
    baseline_recall = baseline_cm['recall']
    baseline_fpr = baseline_cm['fpr']
    baseline_f1 = 2 * baseline_cm['precision'] * baseline_cm['recall'] / (baseline_cm['precision'] + baseline_cm['recall'])
    
    return {
        "threshold": anomaly_threshold,
        "fn_recovered": int(fn_recovered),
        "fn_still_missed": int(fn_still_missed),
        "fn_recovery_rate": float(fn_recovered / baseline_cm['fn']),
        "tn_new_fp": int(tn_new_fp),
        "tn_still_correct": int(tn_still_correct),
        "confusion_matrix": {
            "tp": int(fusion_tp),
            "tn": int(fusion_tn),
            "fp": int(fusion_fp),
            "fn": int(fusion_fn),
        },
        "metrics": {
            "accuracy": float(fusion_accuracy),
            "precision": float(fusion_precision),
            "recall": float(fusion_recall),
            "f1": float(fusion_f1),
            "fpr": float(fusion_fpr),
        },
        "changes": {
            "accuracy": float(fusion_accuracy - baseline_accuracy),
            "recall": float(fusion_recall - baseline_recall),
            "fpr": float(fusion_fpr - baseline_fpr),
            "f1": float(fusion_f1 - baseline_f1),
        },
    }


def evaluate_fusion_at_operating_points(
    outcome_groups: Dict,
    baseline_cm: Dict,
    metrics: List[str] = ['mahalanobis', 'cosine', 'euclidean']
) -> Dict:
    """
    Evaluate OR-fusion at multiple operating points (benign FPR = 1%, 5%, 10%).
    """
    logger.info("\n" + "="*80)
    logger.info("OR-FUSION SIMULATION")
    logger.info("="*80)
    
    results = {}
    
    for metric in metrics:
        logger.info(f"\n{'='*80}")
        logger.info(f"METRIC: {metric.upper()}")
        logger.info(f"{'='*80}")
        
        tn_scores = outcome_groups['tn'][metric]
        
        # Find thresholds at target benign FPR
        target_fprs = [0.01, 0.05, 0.10]
        thresholds = []
        
        for target_fpr in target_fprs:
            # Threshold that achieves target_fpr on TN samples
            threshold = np.percentile(tn_scores, (1 - target_fpr) * 100)
            thresholds.append(threshold)
        
        metric_results = {}
        for target_fpr, threshold in zip(target_fprs, thresholds):
            fusion_result = simulate_or_fusion(outcome_groups, metric, threshold, baseline_cm)
            
            logger.info(f"\nTarget benign FPR: {target_fpr:.0%}")
            logger.info(f"  Threshold: {threshold:.4f}")
            logger.info(f"  FN recovered: {fusion_result['fn_recovered']}/{baseline_cm['fn']} ({fusion_result['fn_recovery_rate']:.1%})")
            logger.info(f"  Additional FP: {fusion_result['tn_new_fp']} (from {baseline_cm['tn']} TN)")
            logger.info(f"  Final confusion: TP={fusion_result['confusion_matrix']['tp']}, TN={fusion_result['confusion_matrix']['tn']}, FP={fusion_result['confusion_matrix']['fp']}, FN={fusion_result['confusion_matrix']['fn']}")
            logger.info(f"  Final recall: {fusion_result['metrics']['recall']:.4f} (Δ={fusion_result['changes']['recall']:+.4f})")
            logger.info(f"  Final FPR: {fusion_result['metrics']['fpr']:.4f} (Δ={fusion_result['changes']['fpr']:+.4f})")
            logger.info(f"  Final F1: {fusion_result['metrics']['f1']:.4f} (Δ={fusion_result['changes']['f1']:+.4f})")
            
            metric_results[f"fpr_{int(target_fpr*100)}"] = fusion_result
        
        results[metric] = metric_results
    
    return results


def create_fn_analysis_table(
    phase2_results: Dict,
    val_data: List[Dict],
    outcome_groups: Dict,
    best_metric: str,
    best_threshold: float
) -> pd.DataFrame:
    """
    Create detailed table of all False Negative samples with anomaly scores.
    """
    logger.info("\n" + "="*80)
    logger.info("FALSE NEGATIVE ANALYSIS")
    logger.info("="*80)
    
    # Reconstruct classifier predictions to identify FN samples
    classifier_probas = []
    classifier_verdicts = []
    labels = []
    sample_ids = []
    domains = []
    texts = []
    
    for sample in val_data:
        sample_ids.append(sample.get('sample_id', 'unknown'))
        labels.append(sample['label'])
        domains.append(sample.get('dataset_source', 'unknown'))
        text = sample.get('tool_output_text', sample.get('text', ''))
        texts.append(text[:100] + '...' if len(text) > 100 else text)
    
    labels = np.array(labels)
    
    # Need to reconstruct probas and verdicts from Phase 2
    # Unfortunately not stored per-sample, only by outcome group
    # We need to match outcome groups back to samples
    
    # Workaround: Use anomaly scores to identify FN samples
    # FN: label=1, classifier_prediction=0
    # We know there are 25 FN samples
    
    fn_indices = []
    for idx, label in enumerate(labels):
        if label == 1:  # Malicious
            # Check if likely FN based on Phase 2 results
            # We have 372 malicious total, 347 TP, 25 FN
            # Cannot perfectly reconstruct without per-sample classifier predictions
            pass
    
    # Alternative: Load outcome_scores which are ordered
    # outcome_scores['fn'] has 25 entries in order
    
    fn_mahal_scores = outcome_groups['fn'][best_metric]
    fn_cosine_scores = outcome_groups['fn']['cosine']
    fn_euclidean_scores = outcome_groups['fn']['euclidean']
    
    # Create table
    fn_rows = []
    for i in range(len(fn_mahal_scores)):
        would_recover = fn_mahal_scores[i] >= best_threshold
        fn_rows.append({
            "FN_Index": i + 1,
            "Mahalanobis_Score": fn_mahal_scores[i],
            "Cosine_Score": fn_cosine_scores[i],
            "Euclidean_Score": fn_euclidean_scores[i],
            "Would_Recover": "YES" if would_recover else "NO",
            "Above_Threshold": would_recover,
        })
    
    fn_df = pd.DataFrame(fn_rows)
    
    logger.info(f"\nFalse Negative Recovery Analysis (threshold={best_threshold:.4f}):")
    logger.info(f"  Total FN: {len(fn_df)}")
    logger.info(f"  Would recover: {fn_df['Above_Threshold'].sum()}")
    logger.info(f"  Would miss: {(~fn_df['Above_Threshold']).sum()}")
    
    logger.info(f"\nFN Score Statistics ({best_metric}):")
    logger.info(f"  Mean: {fn_mahal_scores.mean():.4f}")
    logger.info(f"  Median: {np.median(fn_mahal_scores):.4f}")
    logger.info(f"  Min: {fn_mahal_scores.min():.4f}")
    logger.info(f"  Max: {fn_mahal_scores.max():.4f}")
    logger.info(f"  25th percentile: {np.percentile(fn_mahal_scores, 25):.4f}")
    logger.info(f"  75th percentile: {np.percentile(fn_mahal_scores, 75):.4f}")
    
    return fn_df


def apply_decision_criteria(
    fn_vs_tn_results: Dict,
    fusion_results: Dict,
    baseline_cm: Dict
) -> Dict:
    """
    Apply GO / CONDITIONAL GO / NO-GO decision criteria.
    
    Criteria:
        GO: ≥30% FN recovered, FPR increase ≤5pp, Cohen's d ≥0.5
        CONDITIONAL GO: 10-30% FN recovered, or higher FPR cost
        NO-GO: <10% FN recovered, or unacceptable FPR
    """
    logger.info("\n" + "="*80)
    logger.info("DECISION CRITERIA EVALUATION")
    logger.info("="*80)
    
    # Use best metric (Mahalanobis) at 10% benign FPR operating point
    best_metric = 'mahalanobis'
    best_operating_point = fusion_results[best_metric]['fpr_10']
    
    fn_recovery_rate = best_operating_point['fn_recovery_rate']
    fpr_increase = best_operating_point['changes']['fpr']
    cohens_d = fn_vs_tn_results['cohens_d']
    
    logger.info(f"\nKey Metrics ({best_metric}, 10% benign FPR target):")
    logger.info(f"  FN recovery rate: {fn_recovery_rate:.1%}")
    logger.info(f"  FPR increase: {fpr_increase:+.4f} ({fpr_increase*100:+.2f} pp)")
    logger.info(f"  Cohen's d (FN vs TN): {cohens_d:.4f}")
    logger.info(f"  Baseline FPR: {baseline_cm['fpr']:.4f} ({baseline_cm['fpr']*100:.1f}%)")
    logger.info(f"  Final FPR: {best_operating_point['metrics']['fpr']:.4f} ({best_operating_point['metrics']['fpr']*100:.1f}%)")
    
    # Evaluate criteria
    criteria_met = []
    criteria_failed = []
    
    if fn_recovery_rate >= 0.30:
        criteria_met.append(f"[OK] FN recovery ≥30%: {fn_recovery_rate:.1%}")
    elif fn_recovery_rate >= 0.10:
        criteria_failed.append(f"[PARTIAL] FN recovery 10-30%: {fn_recovery_rate:.1%}")
    else:
        criteria_failed.append(f"[FAIL] FN recovery <10%: {fn_recovery_rate:.1%}")
    
    if fpr_increase <= 0.05:
        criteria_met.append(f"[OK] FPR increase ≤5pp: {fpr_increase*100:+.2f}pp")
    else:
        criteria_failed.append(f"[FAIL] FPR increase >5pp: {fpr_increase*100:+.2f}pp")
    
    if cohens_d >= 0.5:
        criteria_met.append(f"[OK] Cohen's d ≥0.5 (complementarity): {cohens_d:.4f}")
    else:
        criteria_failed.append(f"[FAIL] Cohen's d <0.5 (weak complementarity): {cohens_d:.4f}")
    
    logger.info("\nCriteria Assessment:")
    for criterion in criteria_met:
        logger.info(f"  {criterion}")
    for criterion in criteria_failed:
        logger.info(f"  {criterion}")
    
    # Decision
    if fn_recovery_rate >= 0.30 and fpr_increase <= 0.05 and cohens_d >= 0.5:
        decision = "GO"
        recommendation = "Proceed to Phase 4 (Test Set Evaluation)"
        rationale = "All success criteria met: strong complementarity, good FN recovery, acceptable FPR cost."
    elif fn_recovery_rate >= 0.10 and fpr_increase <= 0.10:
        decision = "CONDITIONAL GO"
        recommendation = "Proceed with caution; consider domain-specific thresholds or additional validation"
        rationale = "Partial success: Some FN recovery but FPR cost or complementarity strength is marginal."
    else:
        decision = "NO-GO"
        recommendation = "Do not proceed to fusion; focus on alternative approaches"
        rationale = "Insufficient FN recovery, excessive FPR cost, or weak complementarity."
    
    # Additional consideration: Baseline FPR is already 31.8%
    final_fpr = best_operating_point['metrics']['fpr']
    if final_fpr > 0.35:
        logger.warning(f"\n[WARNING] Final FPR ({final_fpr*100:.1f}%) exceeds 35% - high false positive burden!")
        if decision == "GO":
            decision = "CONDITIONAL GO"
            recommendation = "Proceed with caution due to high final FPR"
            rationale += " However, final FPR exceeds 35%, which may not be acceptable in production."
    
    logger.info(f"\n{'='*80}")
    logger.info(f"DECISION: {decision}")
    logger.info(f"{'='*80}")
    logger.info(f"Recommendation: {recommendation}")
    logger.info(f"Rationale: {rationale}")
    
    return {
        "decision": decision,
        "recommendation": recommendation,
        "rationale": rationale,
        "criteria_met": criteria_met,
        "criteria_failed": criteria_failed,
        "key_metrics": {
            "fn_recovery_rate": fn_recovery_rate,
            "fpr_increase": fpr_increase,
            "cohens_d": cohens_d,
            "final_fpr": final_fpr,
            "baseline_fpr": baseline_cm['fpr'],
        },
    }


def plot_fn_vs_tn_comparison(outcome_groups: Dict, output_dir: Path):
    """Plot comparison of FN vs TN anomaly scores."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    metrics = ['mahalanobis', 'cosine', 'euclidean']
    
    for idx, metric in enumerate(metrics):
        ax = axes[idx]
        
        fn_scores = outcome_groups['fn'][metric]
        tn_scores = outcome_groups['tn'][metric]
        
        # Histograms
        ax.hist(tn_scores, bins=30, alpha=0.6, label=f'TN (n={len(tn_scores)})', color='green', density=True)
        ax.hist(fn_scores, bins=15, alpha=0.6, label=f'FN (n={len(fn_scores)})', color='red', density=True)
        
        # Means
        ax.axvline(np.mean(tn_scores), color='darkgreen', linestyle='--', linewidth=2, label='TN mean')
        ax.axvline(np.mean(fn_scores), color='darkred', linestyle='--', linewidth=2, label='FN mean')
        
        ax.set_xlabel(f'{metric.capitalize()} Score', fontsize=11)
        ax.set_ylabel('Density', fontsize=11)
        ax.set_title(f'FN vs TN: {metric.capitalize()}', fontsize=12, fontweight='bold')
        ax.legend(fontsize=9)
        ax.grid(alpha=0.3)
    
    plt.tight_layout()
    output_path = output_dir / "fn_vs_tn_comparison.png"
    plt.savefig(output_path, dpi=150)
    plt.close()
    logger.info(f"Saved FN vs TN comparison to {output_path}")


def main():
    # Paths
    base_dir = Path(__file__).parent.parent
    phase2_results_path = base_dir / "evaluation" / "results" / "objective4_validation" / "validation_scores_20261207_231317.json"
    val_data_path = base_dir / "data" / "processed" / "val.json"
    
    # Output paths
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = base_dir / "evaluation" / "results" / "objective4_complementarity"
    output_dir.mkdir(exist_ok=True, parents=True)
    
    results_json = output_dir / f"complementarity_results_{timestamp}.json"
    fn_analysis_csv = output_dir / f"false_negative_analysis_{timestamp}.csv"
    
    logger.info("="*80)
    logger.info("Research Objective 4, Phase 3: Complementarity Experiment")
    logger.info("="*80)
    logger.info(f"Phase 2 results: {phase2_results_path}")
    logger.info(f"Validation data: {val_data_path}")
    logger.info(f"Output directory: {output_dir}")
    
    # Load Phase 2 results
    phase2_results = load_phase2_results(phase2_results_path)
    baseline_cm = phase2_results['classifier_performance']
    
    # Load validation data for confound analysis
    logger.info("\nLoading validation data...")
    with open(val_data_path, "r", encoding="utf-8") as f:
        val_data = json.load(f)
    
    # Extract outcome groups
    outcome_groups = extract_outcome_groups(phase2_results)
    logger.info(f"\nOutcome group sizes:")
    for outcome in ['tp', 'tn', 'fp', 'fn']:
        logger.info(f"  {outcome.upper()}: {len(outcome_groups[outcome]['mahalanobis'])}")
    
    # Analyze confounds
    confound_results = analyze_confounds(phase2_results, val_data)
    
    # Test FN vs TN separation (complementarity)
    fn_vs_tn_results = test_fn_vs_tn_separation(outcome_groups, metric='mahalanobis')
    
    # Evaluate OR-fusion at multiple operating points
    fusion_results = evaluate_fusion_at_operating_points(outcome_groups, baseline_cm)
    
    # Create FN analysis table
    best_metric = 'mahalanobis'
    best_threshold = fusion_results[best_metric]['fpr_10']['threshold']
    fn_analysis_df = create_fn_analysis_table(
        phase2_results, val_data, outcome_groups, best_metric, best_threshold
    )
    
    # Apply decision criteria
    decision_results = apply_decision_criteria(fn_vs_tn_results, fusion_results, baseline_cm)
    
    # Generate plots
    logger.info("\n" + "="*80)
    logger.info("GENERATING VISUALIZATIONS")
    logger.info("="*80)
    plot_fn_vs_tn_comparison(outcome_groups, output_dir)
    
    # Save results
    logger.info("\n" + "="*80)
    logger.info("SAVING RESULTS")
    logger.info("="*80)
    
    final_results = {
        "timestamp": timestamp,
        "datetime": datetime.now().isoformat(),
        "phase2_provenance": {
            "results_file": str(phase2_results_path),
            "model": phase2_results['metadata']['model'],
            "benign_reference": phase2_results['metadata']['benign_reference'],
            "num_validation_samples": phase2_results['metadata']['num_validation_samples'],
        },
        "baseline_classifier": baseline_cm,
        "confound_analysis": confound_results,
        "fn_vs_tn_separation": fn_vs_tn_results,
        "fusion_simulation": fusion_results,
        "decision": decision_results,
    }
    
    logger.info(f"Saving results to {results_json}")
    with open(results_json, "w", encoding="utf-8") as f:
        json.dump(final_results, f, indent=2)
    
    logger.info(f"Saving FN analysis to {fn_analysis_csv}")
    fn_analysis_df.to_csv(fn_analysis_csv, index=False)
    
    logger.info("\n" + "="*80)
    logger.info("PHASE 3 COMPLETE")
    logger.info("="*80)
    logger.info(f"Results: {results_json}")
    logger.info(f"FN Analysis: {fn_analysis_csv}")
    logger.info(f"Visualizations: {output_dir}")
    logger.info(f"\nFinal Decision: {decision_results['decision']}")
    logger.info(f"Recommendation: {decision_results['recommendation']}")
    logger.info("="*80)


if __name__ == "__main__":
    main()
