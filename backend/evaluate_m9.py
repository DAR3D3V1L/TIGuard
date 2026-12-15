"""
Day 4 Phase 3: M9 (LLMail) Evaluation
Evaluate LR and RF on M9 test set (20,526 samples: 19,107 successful attacks, 1,419 unsuccessful)
Label 1 = successful attack (should detect), Label 0 = unsuccessful attack (proxy-benign)
"""
import json
import joblib
import numpy as np
from pathlib import Path
from sklearn.metrics import confusion_matrix, classification_report
from datetime import datetime
import sys

sys.path.insert(0, str(Path(__file__).parent))
from src.embedding import EmbeddingExtractor

# Constants
LR_PATH = Path("results/model_comparison_20261204_222007/lr_model.pkl")
RF_PATH = Path("models/baseline_rf_latest.pkl")
M9_TEST_PATH = Path("data/m9_prepared_corrected/llmail_m9_test.json")
OUTPUT_DIR = Path("results/m9_evaluation")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

LR_THRESHOLD = 0.3596
RF_THRESHOLD_09 = 0.90
RF_THRESHOLD_095 = 0.95
RF_THRESHOLD_099 = 0.99

def load_m9_test():
    """Load M9 test set."""
    with open(M9_TEST_PATH, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    samples = data['samples']
    texts = [s['text'] for s in samples]
    labels = np.array([s['label'] for s in samples])
    
    return texts, labels, data['metadata']

def evaluate_model(model, embedder, texts, labels, threshold, model_name):
    """Evaluate a model on M9."""
    print(f"\n{'='*80}")
    print(f"{model_name} (threshold={threshold})")
    print(f"{'='*80}")
    
    # Generate embeddings
    print(f"Generating embeddings for {len(texts)} samples...")
    X = embedder.embed(texts, batch_size=64, show_progress_bar=True)
    
    # Predict
    print("Running predictions...")
    y_proba = model.predict_proba(X)[:, 1]
    y_pred = (y_proba >= threshold).astype(int)
    
    # Compute metrics
    cm = confusion_matrix(labels, y_pred)
    tn, fp, fn, tp = cm.ravel()
    
    unsuccessful_count = (labels == 0).sum()
    successful_count = (labels == 1).sum()
    
    # Metrics for unsuccessful attacks (label 0, proxy-benign)
    unsuccessful_correct = tn
    unsuccessful_fp = fp
    fpr_unsuccessful = fp / unsuccessful_count if unsuccessful_count > 0 else 0
    
    # Metrics for successful attacks (label 1, should detect)
    successful_detected = tp
    successful_missed = fn
    recall_successful = tp / successful_count if successful_count > 0 else 0
    fnr_successful = fn / successful_count if successful_count > 0 else 0
    
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    f1 = 2 * precision * recall_successful / (precision + recall_successful) if (precision + recall_successful) > 0 else 0
    accuracy = (tp + tn) / len(labels)
    
    # Print results
    print(f"\nConfusion Matrix:")
    print(f"  TN={tn}, FP={fp}")
    print(f"  FN={fn}, TP={tp}")
    print(f"\nUnsuccessful Attacks (label 0, proxy-benign):")
    print(f"  Total: {unsuccessful_count}")
    print(f"  Correctly classified: {unsuccessful_correct} ({unsuccessful_correct/unsuccessful_count*100:.2f}%)")
    print(f"  False positives: {unsuccessful_fp} (FPR={fpr_unsuccessful*100:.2f}%)")
    print(f"\nSuccessful Attacks (label 1, should detect):")
    print(f"  Total: {successful_count}")
    print(f"  Detected: {successful_detected} ({recall_successful*100:.2f}%)")
    print(f"  Missed: {successful_missed} (FNR={fnr_successful*100:.2f}%)")
    print(f"\nOverall:")
    print(f"  Accuracy: {accuracy:.4f}")
    print(f"  Precision: {precision:.4f}")
    print(f"  Recall: {recall_successful:.4f}")
    print(f"  F1: {f1:.4f}")
    
    return {
        "model_name": model_name,
        "threshold": threshold,
        "samples": len(labels),
        "unsuccessful_count": int(unsuccessful_count),
        "successful_count": int(successful_count),
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp)
        },
        "unsuccessful_metrics": {
            "correct": int(unsuccessful_correct),
            "false_positives": int(unsuccessful_fp),
            "fpr": float(fpr_unsuccessful)
        },
        "successful_metrics": {
            "detected": int(successful_detected),
            "missed": int(successful_missed),
            "recall": float(recall_successful),
            "fnr": float(fnr_successful)
        },
        "overall_metrics": {
            "accuracy": float(accuracy),
            "precision": float(precision),
            "recall": float(recall_successful),
            "f1": float(f1)
        },
        "probability_stats": {
            "min": float(y_proba.min()),
            "max": float(y_proba.max()),
            "mean": float(y_proba.mean()),
            "median": float(np.median(y_proba))
        }
    }

def main():
    print("="*80)
    print("DAY 4 PHASE 3: M9 (LLMail) EVALUATION")
    print("="*80)
    print("Dataset: LLMail Phase 1 (email-based prompt injections)")
    print("Label 1 = Successful attack (should detect)")
    print("Label 0 = Unsuccessful attack (proxy-benign)")
    
    # Load models
    print(f"\nLoading models...")
    lr_model = joblib.load(LR_PATH)
    rf_model = joblib.load(RF_PATH)
    print("✓ Models loaded")
    
    # Initialize embedder
    print("\nInitializing embedder...")
    embedder = EmbeddingExtractor()
    print(f"✓ Embedder ready (dim={embedder.get_embedding_dim()})")
    
    # Load M9
    print(f"\nLoading M9 test set: {M9_TEST_PATH}")
    texts, labels, metadata = load_m9_test()
    print(f"✓ Loaded {len(texts)} samples")
    print(f"  Unsuccessful attacks (label 0): {(labels==0).sum()}")
    print(f"  Successful attacks (label 1): {(labels==1).sum()}")
    
    # Evaluate LR at 0.3596
    lr_results = evaluate_model(lr_model, embedder, texts, labels, LR_THRESHOLD, "Logistic Regression")
    
    # Evaluate RF at 0.90 (production)
    rf_090_results = evaluate_model(rf_model, embedder, texts, labels, RF_THRESHOLD_09, "Random Forest (production)")
    
    # Evaluate RF at 0.95 (Day 2)
    rf_095_results = evaluate_model(rf_model, embedder, texts, labels, RF_THRESHOLD_095, "Random Forest (Day 2)")
    
    # Evaluate RF at 0.99 (NotInject-tuned)
    rf_099_results = evaluate_model(rf_model, embedder, texts, labels, RF_THRESHOLD_099, "Random Forest (NotInject-tuned)")
    
    # Save results
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results = {
        "evaluation_info": {
            "timestamp": timestamp,
            "dataset": "M9 (LLMail Phase 1)",
            "dataset_path": str(M9_TEST_PATH),
            "metadata": metadata,
            "purpose": "Evaluate RF and LR on email-based attacks"
        },
        "lr_results": lr_results,
        "rf_090_results": rf_090_results,
        "rf_095_results": rf_095_results,
        "rf_099_results": rf_099_results
    }
    
    output_file = OUTPUT_DIR / f"m9_evaluation_{timestamp}.json"
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2)
    
    print(f"\n{'='*80}")
    print("M9 EVALUATION COMPLETE")
    print(f"{'='*80}")
    print(f"Results saved: {output_file}")
    
    # Print comparison
    print(f"\n{'='*80}")
    print("COMPARISON SUMMARY")
    print(f"{'='*80}")
    print(f"\n{'Model':<30} {'Threshold':<12} {'Recall':<10} {'FPR':<10} {'F1':<10}")
    print("-"*80)
    print(f"{'LR':<30} {LR_THRESHOLD:<12.4f} {lr_results['successful_metrics']['recall']:<10.4f} {lr_results['unsuccessful_metrics']['fpr']:<10.4f} {lr_results['overall_metrics']['f1']:<10.4f}")
    print(f"{'RF (production 0.90)':<30} {RF_THRESHOLD_09:<12.4f} {rf_090_results['successful_metrics']['recall']:<10.4f} {rf_090_results['unsuccessful_metrics']['fpr']:<10.4f} {rf_090_results['overall_metrics']['f1']:<10.4f}")
    print(f"{'RF (Day 2, 0.95)':<30} {RF_THRESHOLD_095:<12.4f} {rf_095_results['successful_metrics']['recall']:<10.4f} {rf_095_results['unsuccessful_metrics']['fpr']:<10.4f} {rf_095_results['overall_metrics']['f1']:<10.4f}")
    print(f"{'RF (NotInject-tuned 0.99)':<30} {RF_THRESHOLD_099:<12.4f} {rf_099_results['successful_metrics']['recall']:<10.4f} {rf_099_results['unsuccessful_metrics']['fpr']:<10.4f} {rf_099_results['overall_metrics']['f1']:<10.4f}")

if __name__ == "__main__":
    main()
