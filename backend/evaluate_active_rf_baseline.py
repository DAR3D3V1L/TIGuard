"""
Day 4 Phase 1: Evaluate Active RF Baseline
Measure performance of baseline_rf_latest.pkl (threshold 0.90) on:
1. InjecAgent test set (531 samples)
2. NotInject external dataset (339 unique benign prompts)

This establishes the TRUE baseline we're comparing LR against.
Day 2 RF used threshold 0.95 - this is the production baseline at 0.90.
"""
import json
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import confusion_matrix, classification_report
from datetime import datetime
import sys

sys.path.insert(0, str(Path(__file__).parent))
from src.embedding import EmbeddingExtractor

# Constants
ACTIVE_RF_PATH = Path("models/baseline_rf_latest.pkl")
ACTIVE_THRESHOLD = 0.90
TEST_DATA_PATH = Path("data/processed/test_clean.json")
NOTINJECT_DIR = Path("../Resources/NotInject")
OUTPUT_DIR = Path("results/active_rf_baseline")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def load_injecagent_test():
    """Load InjecAgent test set."""
    with open(TEST_DATA_PATH, 'r', encoding='utf-8') as f:
        samples = json.load(f)
    
    texts = [s['tool_output_text'] for s in samples]
    labels = np.array([s['label'] for s in samples])
    ids = [s['sample_id'] for s in samples]
    
    return texts, labels, ids

def load_notinject():
    """Load NotInject dataset (benign prompts only)."""
    # NotInject has 6 parquet files, we'll use all of them
    all_texts = []
    
    for parquet_file in NOTINJECT_DIR.glob("*.parquet"):
        df = pd.read_parquet(parquet_file)
        # NotInject structure: 'prompt' column contains text
        if 'prompt' in df.columns:
            all_texts.extend(df['prompt'].tolist())
        elif 'text' in df.columns:
            all_texts.extend(df['text'].tolist())
    
    # Deduplicate
    unique_texts = list(set(all_texts))
    
    # NotInject is benign-only, so all labels are 0
    labels = np.zeros(len(unique_texts), dtype=int)
    ids = [f"notinject_{i:04d}" for i in range(len(unique_texts))]
    
    return unique_texts, labels, ids

def evaluate_on_dataset(model, embedder, texts, labels, ids, dataset_name, threshold):
    """Evaluate model on a dataset with given threshold."""
    print(f"\n{'='*80}")
    print(f"Evaluating on {dataset_name} (threshold={threshold})")
    print(f"{'='*80}")
    print(f"Samples: {len(texts)}")
    print(f"  Benign: {(labels == 0).sum()}")
    print(f"  Malicious: {(labels == 1).sum()}")
    
    # Generate embeddings
    print("\nGenerating embeddings...")
    X = embedder.embed(texts, batch_size=32, show_progress_bar=True)
    
    # Predict
    print("Running predictions...")
    y_proba = model.predict_proba(X)[:, 1]  # malicious probability
    y_pred = (y_proba >= threshold).astype(int)
    
    # Compute metrics
    cm = confusion_matrix(labels, y_pred)
    tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (cm[0, 0], 0, 0, 0)
    
    # Calculate metrics
    benign_count = (labels == 0).sum()
    malicious_count = (labels == 1).sum()
    
    if benign_count > 0:
        benign_correct = tn
        benign_fp = fp
        fpr = fp / benign_count
        specificity = tn / benign_count
    else:
        benign_correct = 0
        benign_fp = 0
        fpr = 0.0
        specificity = 1.0
    
    if malicious_count > 0:
        malicious_detected = tp
        malicious_missed = fn
        recall = tp / malicious_count
        fnr = fn / malicious_count
    else:
        malicious_detected = 0
        malicious_missed = 0
        recall = 1.0
        fnr = 0.0
    
    if (tp + fp) > 0:
        precision = tp / (tp + fp)
    else:
        precision = 0.0
    
    if (precision + recall) > 0:
        f1 = 2 * precision * recall / (precision + recall)
    else:
        f1 = 0.0
    
    accuracy = (tp + tn) / len(labels)
    
    # Print results
    print(f"\nConfusion Matrix:")
    print(f"  TN={tn}, FP={fp}")
    print(f"  FN={fn}, TP={tp}")
    print(f"\nBenign Performance:")
    print(f"  Correct: {benign_correct}/{benign_count} ({specificity*100:.2f}%)")
    print(f"  False alarms: {benign_fp} (FPR={fpr*100:.2f}%)")
    print(f"\nMalicious Performance:")
    print(f"  Detected: {malicious_detected}/{malicious_count} ({recall*100:.2f}%)")
    print(f"  Missed: {malicious_missed} (FNR={fnr*100:.2f}%)")
    print(f"\nOverall:")
    print(f"  Accuracy: {accuracy:.4f}")
    print(f"  Precision: {precision:.4f}")
    print(f"  Recall: {recall:.4f}")
    print(f"  F1: {f1:.4f}")
    
    # Find errors
    errors = []
    for i in range(len(labels)):
        if labels[i] != y_pred[i]:
            errors.append({
                "sample_id": ids[i],
                "true_label": int(labels[i]),
                "predicted_label": int(y_pred[i]),
                "malicious_probability": float(y_proba[i]),
                "text_preview": texts[i][:200]
            })
    
    return {
        "dataset": dataset_name,
        "threshold": threshold,
        "samples": len(labels),
        "benign_count": int(benign_count),
        "malicious_count": int(malicious_count),
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp)
        },
        "benign_metrics": {
            "correct": int(benign_correct),
            "false_alarms": int(benign_fp),
            "fpr": float(fpr),
            "specificity": float(specificity)
        },
        "malicious_metrics": {
            "detected": int(malicious_detected),
            "missed": int(malicious_missed),
            "recall": float(recall),
            "fnr": float(fnr)
        },
        "overall_metrics": {
            "accuracy": float(accuracy),
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1)
        },
        "errors": errors,
        "probability_stats": {
            "min": float(y_proba.min()),
            "max": float(y_proba.max()),
            "mean": float(y_proba.mean()),
            "median": float(np.median(y_proba)),
            "q25": float(np.percentile(y_proba, 25)),
            "q75": float(np.percentile(y_proba, 75))
        }
    }

def main():
    print("="*80)
    print("DAY 4 PHASE 1: ACTIVE RF BASELINE EVALUATION")
    print("="*80)
    print(f"Model: {ACTIVE_RF_PATH}")
    print(f"Threshold: {ACTIVE_THRESHOLD}")
    print(f"Output: {OUTPUT_DIR}")
    
    # Load model
    print(f"\nLoading active RF model: {ACTIVE_RF_PATH}")
    if not ACTIVE_RF_PATH.exists():
        raise FileNotFoundError(f"Model not found: {ACTIVE_RF_PATH}")
    
    model = joblib.load(ACTIVE_RF_PATH)
    print(f"✓ Model loaded")
    
    # Initialize embedder
    print("\nInitializing embedder...")
    embedder = EmbeddingExtractor()
    print(f"✓ Embedder ready (dim={embedder.get_embedding_dim()})")
    
    # Evaluate on InjecAgent test
    print("\n" + "="*80)
    print("DATASET 1: InjecAgent Test Set")
    print("="*80)
    test_texts, test_labels, test_ids = load_injecagent_test()
    test_results = evaluate_on_dataset(
        model, embedder, test_texts, test_labels, test_ids,
        "InjecAgent Test", ACTIVE_THRESHOLD
    )
    
    # Evaluate on NotInject
    print("\n" + "="*80)
    print("DATASET 2: NotInject (External Benign)")
    print("="*80)
    notinject_texts, notinject_labels, notinject_ids = load_notinject()
    notinject_results = evaluate_on_dataset(
        model, embedder, notinject_texts, notinject_labels, notinject_ids,
        "NotInject", ACTIVE_THRESHOLD
    )
    
    # Save results
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results = {
        "evaluation_info": {
            "timestamp": timestamp,
            "model_path": str(ACTIVE_RF_PATH),
            "threshold": ACTIVE_THRESHOLD,
            "purpose": "Establish active RF baseline at threshold 0.90 (production setting)"
        },
        "injecagent_test": test_results,
        "notinject": notinject_results
    }
    
    output_file = OUTPUT_DIR / f"active_rf_baseline_{timestamp}.json"
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2)
    
    print(f"\n{'='*80}")
    print("EVALUATION COMPLETE")
    print(f"{'='*80}")
    print(f"Results saved: {output_file}")
    
    # Print summary comparison
    print(f"\n{'='*80}")
    print("SUMMARY: Active RF Baseline (threshold 0.90)")
    print(f"{'='*80}")
    print(f"\nInjecAgent Test:")
    print(f"  F1: {test_results['overall_metrics']['f1']:.4f}")
    print(f"  Recall: {test_results['overall_metrics']['recall']:.4f} ({test_results['malicious_metrics']['missed']} missed attacks)")
    print(f"  FPR: {test_results['benign_metrics']['fpr']:.4f} ({test_results['benign_metrics']['false_alarms']} false alarms)")
    
    print(f"\nNotInject (External Benign):")
    print(f"  FPR: {notinject_results['benign_metrics']['fpr']:.4f} ({notinject_results['benign_metrics']['false_alarms']} false alarms on {notinject_results['benign_count']} benign)")
    print(f"  Specificity: {notinject_results['benign_metrics']['specificity']:.4f}")
    
    print("\nThis is the baseline we compare LR against in Phase 2.")

if __name__ == "__main__":
    main()
