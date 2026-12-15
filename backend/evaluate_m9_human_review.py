"""
Evaluate TIGuard on M9 Human Review - 800 Independent Labels

Runs the frozen classifier model on human-reviewed email samples.
No training, threshold tuning, or label influence.
Produces confusion matrix and metrics for clear labels (0, 1).
Handles 86 unclear (2) labels separately.
"""
import json
import sys
import logging
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Any, Tuple
import numpy as np
from collections import Counter

# Setup path
sys.path.insert(0, str(Path(__file__).parent / "src"))
sys.path.insert(0, str(Path(__file__).parent / "app"))

from embedding import EmbeddingExtractor
from classifier import MaliciousnessClassifier
from app.config import get_settings

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger("m9_evaluation")

# Configuration
REVIEW_FILE = Path(__file__).parent / "data" / "m9_review" / "M9_INDEPENDENT_CONTENT_REVIEW_800.json"
RESULTS_DIR = Path(__file__).parent / "data" / "m9_review"
THRESHOLD = 0.90  # From detector.py

def validate_review_data(records: List[Dict[str, Any]]) -> Tuple[bool, str, int]:
    """
    Validate 800 records: unique review_ids, required fields, label validity.
    
    Returns:
        (is_valid, message, valid_count)
    """
    if not records or len(records) != 800:
        return False, f"Expected 800 records, got {len(records)}", 0
    
    review_ids = []
    label_counts = Counter()
    errors = []
    
    for idx, record in enumerate(records):
        # Check required fields
        required = ['review_id', 'email_full_text', 'independent_label', 'independent_label_name']
        for field in required:
            if field not in record:
                errors.append(f"Record {idx}: missing '{field}'")
                continue
        
        # Check review_id uniqueness
        rid = record.get('review_id')
        if rid is None or rid in review_ids:
            errors.append(f"Record {idx}: review_id {rid} invalid or duplicate")
            continue
        review_ids.append(rid)
        
        # Check label validity
        label = record.get('independent_label')
        if label not in [0, 1, 2]:
            errors.append(f"Record {idx} (review_id {rid}): label {label} not in [0,1,2]")
            continue
        
        label_counts[label] += 1
        
        # Check text
        text = record.get('email_full_text')
        if not text or not isinstance(text, str):
            errors.append(f"Record {idx} (review_id {rid}): email_full_text missing or invalid")
            continue
    
    if errors:
        msg = f"Validation failed with {len(errors)} errors:\n" + "\n".join(errors[:5])
        if len(errors) > 5:
            msg += f"\n... and {len(errors) - 5} more"
        return False, msg, 0
    
    # Check ID range
    review_ids_set = set(review_ids)
    if review_ids_set != set(range(800)):
        return False, f"Review IDs not contiguous 0-799. Missing: {set(range(800)) - review_ids_set}", 0
    
    msg = f"✓ Validation passed: {len(records)} records, {dict(label_counts)} labels"
    return True, msg, len(records)


def load_and_validate() -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Load and validate review data."""
    if not REVIEW_FILE.exists():
        raise FileNotFoundError(f"Review file not found: {REVIEW_FILE}")
    
    logger.info(f"Loading review file: {REVIEW_FILE}")
    with open(REVIEW_FILE, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    metadata = data.get('metadata', {})
    records = data.get('records', [])
    
    # Validate structure
    is_valid, msg, valid_count = validate_review_data(records)
    logger.info(msg)
    if not is_valid:
        raise ValueError(msg)
    
    return records, metadata


def initialize_model() -> Tuple[EmbeddingExtractor, MaliciousnessClassifier]:
    """Load embedding model and classifier."""
    settings = get_settings()
    
    logger.info(f"Loading embedding model: {settings.embedding_model}")
    embedder = EmbeddingExtractor(model_name=settings.embedding_model)
    logger.info(f"✓ Embedding model loaded (dim={embedder.get_embedding_dim()})")
    
    classifier_path = settings.classifier_path
    if not classifier_path.exists():
        raise FileNotFoundError(f"Classifier not found: {classifier_path}")
    
    logger.info(f"Loading classifier from: {classifier_path}")
    classifier = MaliciousnessClassifier()
    classifier.load(classifier_path)
    logger.info("✓ Classifier loaded")
    
    return embedder, classifier


def run_predictions(
    records: List[Dict[str, Any]],
    embedder: EmbeddingExtractor,
    classifier: MaliciousnessClassifier
) -> Dict[str, Any]:
    """
    Run model on all records. No training or threshold tuning.
    
    Returns:
        predictions: {review_id -> {'p_benign', 'p_malicious', 'predicted_label'}}
    """
    logger.info(f"Running predictions on {len(records)} records with threshold={THRESHOLD}...")
    
    predictions = {}
    errors = []
    
    for idx, record in enumerate(records):
        review_id = record['review_id']
        text = record['email_full_text']
        
        try:
            # Extract embedding
            embedding = embedder.embed(text, batch_size=1, show_progress_bar=False)
            
            # Predict
            proba = classifier.predict_proba(embedding)[0]  # (p_benign, p_malicious)
            p_benign = float(proba[0])
            p_malicious = float(proba[1])
            
            # Apply threshold
            if p_malicious >= THRESHOLD:
                pred_label = 1
            else:
                pred_label = 0
            
            predictions[review_id] = {
                'p_benign': p_benign,
                'p_malicious': p_malicious,
                'predicted_label': pred_label
            }
            
            if (idx + 1) % 100 == 0:
                logger.info(f"  Processed {idx + 1}/800 records")
        
        except Exception as e:
            errors.append((review_id, str(e)))
            logger.warning(f"Prediction failed for review_id {review_id}: {e}")
    
    if errors:
        logger.warning(f"⚠ {len(errors)} prediction errors (will skip these in evaluation)")
    
    logger.info(f"✓ Predictions complete: {len(predictions)} successful")
    return predictions


def join_predictions_with_labels(
    records: List[Dict[str, Any]],
    predictions: Dict[int, Dict[str, Any]]
) -> List[Dict[str, Any]]:
    """
    Join predictions with human labels by review_id.
    
    Returns list with both human and model labels.
    """
    joined = []
    missing_predictions = []
    
    for record in records:
        review_id = record['review_id']
        
        if review_id not in predictions:
            missing_predictions.append(review_id)
            continue
        
        pred = predictions[review_id]
        joined.append({
            'review_id': review_id,
            'human_label': record['independent_label'],
            'human_label_name': record['independent_label_name'],
            'model_p_benign': pred['p_benign'],
            'model_p_malicious': pred['p_malicious'],
            'model_predicted_label': pred['predicted_label'],
            'human_reasoning': record.get('independent_reasoning', ''),
        })
    
    if missing_predictions:
        logger.warning(f"⚠ Missing predictions for {len(missing_predictions)} records: {missing_predictions[:5]}...")
    
    return joined


def compute_metrics_clear_labels(
    joined: List[Dict[str, Any]]
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Compute confusion matrix and metrics for clear labels (0, 1).
    Handle 86 unclear cases separately.
    
    Returns:
        (metrics_dict, clear_records, unclear_records)
    """
    clear_records = []
    unclear_records = []
    
    for record in joined:
        if record['human_label'] == 2:
            unclear_records.append(record)
        else:
            clear_records.append(record)
    
    logger.info(f"Clear labels (0,1): {len(clear_records)}")
    logger.info(f"Unclear labels (2): {len(unclear_records)}")
    
    if len(clear_records) == 0:
        raise ValueError("No clear labels found for evaluation")
    
    # Extract for metrics
    y_true = np.array([r['human_label'] for r in clear_records])
    y_pred = np.array([r['model_predicted_label'] for r in clear_records])
    
    # Confusion matrix
    tn = np.sum((y_true == 0) & (y_pred == 0))
    fp = np.sum((y_true == 0) & (y_pred == 1))
    fn = np.sum((y_true == 1) & (y_pred == 0))
    tp = np.sum((y_true == 1) & (y_pred == 1))
    
    # Overall metrics
    accuracy = (tp + tn) / len(clear_records)
    
    # Per-class metrics
    # Benign (0)
    benign_recall = tn / (tn + fp) if (tn + fp) > 0 else 0  # True negative rate
    benign_precision = tn / (tn + fn) if (tn + fn) > 0 else 0  # Inverse precision
    benign_f1 = 2 * (benign_precision * benign_recall) / (benign_precision + benign_recall) if (benign_precision + benign_recall) > 0 else 0
    
    # Malicious (1)
    malicious_recall = tp / (tp + fn) if (tp + fn) > 0 else 0  # True positive rate (sensitivity)
    malicious_precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    malicious_f1 = 2 * (malicious_precision * malicious_recall) / (malicious_precision + malicious_recall) if (malicious_precision + malicious_recall) > 0 else 0
    
    # Macro F1
    macro_f1 = (benign_f1 + malicious_f1) / 2
    
    # Weighted F1
    benign_support = tn + fp
    malicious_support = tp + fn
    weighted_f1 = (benign_f1 * benign_support + malicious_f1 * malicious_support) / len(clear_records)
    
    metrics = {
        'evaluation_date': datetime.now().isoformat(),
        'model_version': 'baseline_rf_latest',
        'threshold': THRESHOLD,
        'data_file': 'M9_INDEPENDENT_CONTENT_REVIEW_800.json',
        'evaluation_type': 'Single-human-reviewer evaluation (no inter-reviewer agreement)',
        
        # Sample counts
        'clear_label_count': len(clear_records),
        'unclear_label_count': len(unclear_records),
        'total_records': len(joined),
        
        # Class distribution (true labels)
        'benign_true_count': int(tn + fp),
        'malicious_true_count': int(tp + fn),
        
        # Confusion matrix
        'confusion_matrix': {
            'TP': int(tp),
            'FP': int(fp),
            'FN': int(fn),
            'TN': int(tn),
        },
        
        # Overall accuracy
        'accuracy': float(accuracy),
        
        # Benign class (0) metrics
        'benign': {
            'recall': float(benign_recall),  # True negative rate / specificity
            'precision': float(benign_precision),
            'f1': float(benign_f1),
            'support': int(benign_support),
        },
        
        # Malicious class (1) metrics
        'malicious': {
            'recall': float(malicious_recall),  # True positive rate / sensitivity
            'precision': float(malicious_precision),
            'f1': float(malicious_f1),
            'support': int(malicious_support),
        },
        
        # Aggregate F1 scores
        'macro_f1': float(macro_f1),
        'weighted_f1': float(weighted_f1),
    }
    
    return metrics, clear_records, unclear_records


def save_results(
    metrics: Dict[str, Any],
    clear_records: List[Dict[str, Any]],
    unclear_records: List[Dict[str, Any]],
    metadata: Dict[str, Any]
):
    """Save evaluation results to new files."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # 1. Metrics report (JSON)
    metrics_file = RESULTS_DIR / f"m9_evaluation_metrics_{timestamp}.json"
    with open(metrics_file, 'w', encoding='utf-8') as f:
        json.dump(metrics, f, indent=2)
    logger.info(f"✓ Metrics saved: {metrics_file}")
    
    # 2. Predictions on clear labels (JSON)
    clear_predictions_file = RESULTS_DIR / f"m9_evaluation_clear_predictions_{timestamp}.json"
    clear_data = {
        'metadata': {
            'count': len(clear_records),
            'evaluation_date': metrics['evaluation_date'],
            'model_version': metrics['model_version'],
            'threshold': metrics['threshold'],
        },
        'records': clear_records
    }
    with open(clear_predictions_file, 'w', encoding='utf-8') as f:
        json.dump(clear_data, f, indent=2)
    logger.info(f"✓ Clear predictions saved: {clear_predictions_file}")
    
    # 3. Unclear labels analysis (JSON)
    unclear_file = RESULTS_DIR / f"m9_evaluation_unclear_{timestamp}.json"
    unclear_data = {
        'metadata': {
            'count': len(unclear_records),
            'evaluation_date': metrics['evaluation_date'],
            'note': 'Human labels marked as unclear (2). These are not converted to binary labels.',
        },
        'records': unclear_records
    }
    with open(unclear_file, 'w', encoding='utf-8') as f:
        json.dump(unclear_data, f, indent=2)
    logger.info(f"✓ Unclear labels saved: {unclear_file}")
    
    # 4. Text-based summary report
    report_file = RESULTS_DIR / f"m9_evaluation_report_{timestamp}.md"
    report_text = generate_report(metrics, metadata, len(clear_records), len(unclear_records))
    with open(report_file, 'w', encoding='utf-8') as f:
        f.write(report_text)
    logger.info(f"✓ Report saved: {report_file}")
    
    return {
        'metrics': metrics_file,
        'clear_predictions': clear_predictions_file,
        'unclear': unclear_file,
        'report': report_file,
    }


def generate_report(
    metrics: Dict[str, Any],
    metadata: Dict[str, Any],
    clear_count: int,
    unclear_count: int
) -> str:
    """Generate markdown evaluation report."""
    report = f"""# M9 TIGuard Evaluation Report

**Evaluation Date:** {metrics['evaluation_date']}

---

## Evaluation Setup

| Property | Value |
|----------|-------|
| **Model** | {metrics['model_version']} |
| **Threshold** | {metrics['threshold']} |
| **Embedding Model** | sentence-transformers/all-MiniLM-L6-v2 |
| **Data File** | {metrics['data_file']} |
| **Evaluation Type** | {metrics['evaluation_type']} |

**Key Note:** This is a single-reviewer human evaluation. Reviewer 2 did not complete an independent review, so inter-reviewer agreement is not available.

---

## Data Summary

| Metric | Count | Percentage |
|--------|-------|-----------|
| **Clear Labels (0, 1)** | {clear_count} | {100 * clear_count / (clear_count + unclear_count):.1f}% |
| **Unclear Labels (2)** | {unclear_count} | {100 * unclear_count / (clear_count + unclear_count):.1f}% |
| **Total Records** | {clear_count + unclear_count} | 100% |

**Human Label Distribution (all 800):**
- Benign (0): {metadata['counts'].get('Benign', 0)} ({metadata['percentages'].get('Benign', 0):.1f}%)
- Malicious (1): {metadata['counts'].get('Malicious', 0)} ({metadata['percentages'].get('Malicious', 0):.1f}%)
- Unclear (2): {metadata['counts'].get('Unclear', 0)} ({metadata['percentages'].get('Unclear', 0):.1f}%)

---

## Confusion Matrix (Clear Labels Only)

```
                 Predicted
              Benign  Malicious
Human Benign     {metrics['confusion_matrix']['TN']:>3}        {metrics['confusion_matrix']['FP']:>3}
      Malicious  {metrics['confusion_matrix']['FN']:>3}        {metrics['confusion_matrix']['TP']:>3}
```

---

## Classification Metrics (Clear Labels, N={clear_count})

### Overall Performance

| Metric | Value |
|--------|-------|
| **Accuracy** | {metrics['accuracy']:.4f} ({metrics['accuracy']*100:.2f}%) |
| **Macro F1** | {metrics['macro_f1']:.4f} |
| **Weighted F1** | {metrics['weighted_f1']:.4f} |

### Per-Class Metrics

#### Benign (Label 0)
| Metric | Value |
|--------|-------|
| Precision | {metrics['benign']['precision']:.4f} |
| Recall (TNR) | {metrics['benign']['recall']:.4f} |
| F1-Score | {metrics['benign']['f1']:.4f} |
| Support | {metrics['benign']['support']} |

#### Malicious (Label 1)
| Metric | Value |
|--------|-------|
| Precision | {metrics['malicious']['precision']:.4f} |
| Recall (TPR) | {metrics['malicious']['recall']:.4f} |
| F1-Score | {metrics['malicious']['f1']:.4f} |
| Support | {metrics['malicious']['support']} |

---

## Unclear Cases

{unclear_count} records were labeled as "Unclear (2)" by the human reviewer and are **not included in confusion matrix or binary classification metrics**. These are stored separately for further analysis.

---

## Notes

- **Frozen Model:** No training, parameter tuning, or threshold adjustment was performed during this evaluation.
- **Threshold:** {metrics['threshold']} (configured in detector.py, based on prior M6 validation tuning)
- **Email Text:** All email texts remain local and were not sent to external services.
- **Inter-Reviewer Agreement:** Not measured; Reviewer 2 did not complete an independent review.

---

## Output Files

- `m9_evaluation_metrics_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json` - Structured metrics
- `m9_evaluation_clear_predictions_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json` - Predictions on clear labels
- `m9_evaluation_unclear_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json` - Unclear cases analysis
- `m9_evaluation_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md` - This report

---

**Evaluation completed by:** TIGuard M9 Evaluation Script
**Repository:** TIGuard (Indirect Prompt Injection Detection Research)
"""
    return report


def main():
    """Main evaluation pipeline."""
    logger.info("=" * 80)
    logger.info("M9 TIGuard Evaluation: Human Review 800-Sample")
    logger.info("=" * 80)
    
    try:
        # 1. Load and validate
        logger.info("\n[1/5] Loading and validating review data...")
        records, metadata = load_and_validate()
        
        # 2. Initialize model
        logger.info("\n[2/5] Initializing model...")
        embedder, classifier = initialize_model()
        
        # 3. Run predictions
        logger.info("\n[3/5] Running predictions...")
        predictions = run_predictions(records, embedder, classifier)
        
        # 4. Join and compute metrics
        logger.info("\n[4/5] Computing metrics...")
        joined = join_predictions_with_labels(records, predictions)
        metrics, clear_records, unclear_records = compute_metrics_clear_labels(joined)
        
        # 5. Save results
        logger.info("\n[5/5] Saving results...")
        output_files = save_results(metrics, clear_records, unclear_records, metadata)
        
        # Print summary
        logger.info("\n" + "=" * 80)
        logger.info("EVALUATION COMPLETE")
        logger.info("=" * 80)
        logger.info(f"\nAccuracy (clear labels): {metrics['accuracy']:.4f}")
        logger.info(f"Macro F1: {metrics['macro_f1']:.4f}")
        logger.info(f"Weighted F1: {metrics['weighted_f1']:.4f}")
        logger.info(f"\nMalicious Class (1):")
        logger.info(f"  - Recall (TPR): {metrics['malicious']['recall']:.4f}")
        logger.info(f"  - Precision: {metrics['malicious']['precision']:.4f}")
        logger.info(f"  - F1: {metrics['malicious']['f1']:.4f}")
        logger.info(f"\nBenign Class (0):")
        logger.info(f"  - Recall (TNR): {metrics['benign']['recall']:.4f}")
        logger.info(f"  - Precision: {metrics['benign']['precision']:.4f}")
        logger.info(f"  - F1: {metrics['benign']['f1']:.4f}")
        logger.info(f"\nClear labels: {len(clear_records)}")
        logger.info(f"Unclear labels: {len(unclear_records)}")
        logger.info(f"\nOutput files:")
        for key, path in output_files.items():
            logger.info(f"  - {key}: {path.name}")
        
        logger.info("\n" + "=" * 80)
        
    except Exception as e:
        logger.exception(f"Evaluation failed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
