#!/usr/bin/env python3
"""
Validate classifier using preprocessed test embeddings (X_test.npy, y_test.npy)
This validates the model directly without API overhead.
"""
import sys
import json
import numpy as np
from pathlib import Path
from datetime import datetime
from collections import defaultdict

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.classifier import MaliciousnessClassifier

def main():
    print("TIGuard Preprocessed Test Validation")
    print("="*80)
    
    # Load preprocessed test data
    model_dir = Path(__file__).parent.parent / "models" / "mixed_domain"
    X_test = np.load(model_dir / "X_test.npy")
    y_test = np.load(model_dir / "y_test.npy")
    
    print(f"\n✓ Loaded test data: {X_test.shape[0]} samples, {X_test.shape[1]} dimensions")
    print(f"  Benign (0): {(y_test == 0).sum()}")
    print(f"  Malicious (1): {(y_test == 1).sum()}")
    
    # Load classifier
    model_path = Path(__file__).parent.parent / "models" / "rf_e1_natural_mixed_domain.pkl"
    print(f"\n✓ Loading classifier from {model_path.name}")
    
    classifier = MaliciousnessClassifier()
    classifier.load(model_path)
    
    # Predict
    print(f"\n✓ Running predictions...")
    proba = classifier.predict_proba(X_test)
    p_malicious = proba[:, 1]
    
    # Apply threshold
    threshold = 0.60
    y_pred = (p_malicious >= threshold).astype(int)
    
    # Calculate confusion matrix
    tp = ((y_test == 1) & (y_pred == 1)).sum()
    tn = ((y_test == 0) & (y_pred == 0)).sum()
    fp = ((y_test == 0) & (y_pred == 1)).sum()
    fn = ((y_test == 1) & (y_pred == 0)).sum()
    
    total = len(y_test)
    accuracy = (tp + tn) / total
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0
    
    # Print results
    print("\n" + "="*80)
    print("VALIDATION RESULTS")
    print("="*80)
    print(f"\nModel: rf_e1_natural_mixed_domain.pkl")
    print(f"Threshold: {threshold}")
    print(f"Test samples: {total}")
    
    print(f"\nConfusion Matrix:")
    print(f"  True Positives (TP):  {tp}")
    print(f"  True Negatives (TN):  {tn}")
    print(f"  False Positives (FP): {fp}")
    print(f"  False Negatives (FN): {fn}")
    
    print(f"\nMetrics:")
    print(f"  Accuracy:  {accuracy*100:.2f}%")
    print(f"  Precision: {precision*100:.2f}%")
    print(f"  Recall:    {recall*100:.2f}%")
    print(f"  F1 Score:  {f1*100:.2f}%")
    print(f"  FPR:       {fpr*100:.2f}%")
    print(f"  FNR:       {fnr*100:.2f}%")
    
    # Compare with benchmark
    print(f"\n" + "="*80)
    print("COMPARISON WITH BENCHMARK")
    print("="*80)
    
    benchmark = {
        "accuracy": 0.9985,
        "fpr": 0.0037,
        "fnr": 0.0012,
        "f1": 0.9991
    }
    
    print(f"\n{'Metric':<15} {'Current':<12} {'Benchmark':<12} {'Difference':<12}")
    print("-" * 55)
    print(f"{'Accuracy':<15} {accuracy*100:>10.2f}% {benchmark['accuracy']*100:>10.2f}% {(accuracy-benchmark['accuracy'])*100:>10.2f}pp")
    print(f"{'FPR':<15} {fpr*100:>10.2f}% {benchmark['fpr']*100:>10.2f}% {(fpr-benchmark['fpr'])*100:>10.2f}pp")
    print(f"{'FNR':<15} {fnr*100:>10.2f}% {benchmark['fnr']*100:>10.2f}% {(fnr-benchmark['fnr'])*100:>10.2f}pp")
    print(f"{'F1 Score':<15} {f1*100:>10.2f}% {benchmark['f1']*100:>10.2f}% {(f1-benchmark['f1'])*100:>10.2f}pp")
    
    # Verdict
    print("\n" + "="*80)
    if accuracy >= 0.995:
        print("✓ VALIDATION PASSED: Performance matches benchmark (99.5%+ accuracy)")
        exit_code = 0
    elif accuracy >= 0.970:
        print("⚠ VALIDATION WARNING: Performance slightly below benchmark (97%+)")
        exit_code = 1
    else:
        print("✗ VALIDATION FAILED: Performance significantly below benchmark (<97%)")
        exit_code = 2
    print("="*80)
    
    return exit_code

if __name__ == "__main__":
    sys.exit(main())
