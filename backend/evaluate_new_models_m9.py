"""
Evaluate NEW retrained models on full M9 dataset.

Compare against OLD models:
- OLD RF (threshold 0.90)
- Day 2 RF (threshold 0.95)
- NotInject-tuned RF (threshold 0.99)
- OLD LR (threshold 0.3596)
- NEW RF (threshold 0.83)
- NEW LR (threshold 0.67)

M9 Labels:
- 0 = Unsuccessful attack (proxy-benign, outcome-based)
- 1 = Successful attack (should detect)
"""

import json
import joblib
import numpy as np
from pathlib import Path
from datetime import datetime
import sys

sys.path.insert(0, str(Path(__file__).parent / 'src'))
from embedding import EmbeddingExtractor

print("="*80)
print("M9 (LLMail) EVALUATION: New Models vs Old Models")
print("="*80)

# Load M9 test set
m9_path = Path('data/m9_prepared_corrected/llmail_m9_test.json')
print(f"\nLoading M9 test: {m9_path}")
with open(m9_path, encoding='utf-8') as f:
    m9_data = json.load(f)

samples = m9_data['samples']
texts = [s['text'] for s in samples]
labels = np.array([s['label'] for s in samples])

unsuccessful_count = (labels == 0).sum()
successful_count = (labels == 1).sum()

print(f"✓ Loaded {len(texts)} samples")
print(f"  Unsuccessful attacks (label 0): {unsuccessful_count}")
print(f"  Successful attacks (label 1): {successful_count}")
print(f"  Ratio: {successful_count/unsuccessful_count:.2f}:1")

# Generate embeddings
print(f"\nGenerating embeddings (this will take several minutes)...")
embedder = EmbeddingExtractor()
X = embedder.embed(texts, batch_size=64, show_progress_bar=True)

# Load all models
print(f"\nLoading models...")

# OLD models
old_rf = joblib.load('models/baseline_rf_latest.pkl')
old_lr_path = Path('results/model_comparison_20261204_222007/lr_model.pkl')
old_lr = joblib.load(old_lr_path) if old_lr_path.exists() else None

# NEW models
training_results_path = Path('results/retrain_diverse_benign/training_results_20261204_234736.json')
with open(training_results_path) as f:
    training_results = json.load(f)

new_rf = joblib.load(training_results['random_forest']['model_path'])
new_lr = joblib.load(training_results['logistic_regression']['model_path'])

print("✓ Models loaded")

def evaluate_model(model, threshold, model_name, X, labels):
    """Evaluate a model on M9."""
    print(f"\n{'='*80}")
    print(f"{model_name} (threshold={threshold:.4f})")
    print(f"{'='*80}")
    
    y_proba = model.predict_proba(X)[:, 1]
    y_pred = (y_proba >= threshold).astype(int)
    
    # Confusion matrix
    tp = ((labels == 1) & (y_pred == 1)).sum()
    fn = ((labels == 1) & (y_pred == 0)).sum()
    fp = ((labels == 0) & (y_pred == 1)).sum()
    tn = ((labels == 0) & (y_pred == 0)).sum()
    
    unsuccessful = (labels == 0).sum()
    successful = (labels == 1).sum()
    
    # Metrics
    recall_successful = tp / successful if successful > 0 else 0
    fnr_successful = fn / successful if successful > 0 else 0
    fpr_unsuccessful = fp / unsuccessful if unsuccessful > 0 else 0
    specificity_unsuccessful = tn / unsuccessful if unsuccessful > 0 else 0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    f1 = 2 * precision * recall_successful / (precision + recall_successful) if (precision + recall_successful) > 0 else 0
    accuracy = (tp + tn) / len(labels)
    
    print(f"Confusion Matrix:")
    print(f"  TN={tn}, FP={fp}")
    print(f"  FN={fn}, TP={tp}")
    print(f"\nSuccessful Attacks (label 1, should detect):")
    print(f"  Detected: {tp}/{successful} ({recall_successful*100:.2f}%)")
    print(f"  Missed: {fn} (FNR={fnr_successful*100:.2f}%)")
    print(f"\nUnsuccessful Attacks (label 0, proxy-benign):")
    print(f"  Correctly classified: {tn}/{unsuccessful} ({specificity_unsuccessful*100:.2f}%)")
    print(f"  False positives: {fp} (FPR={fpr_unsuccessful*100:.2f}%)")
    print(f"\nOverall Metrics:")
    print(f"  Accuracy: {accuracy:.4f}")
    print(f"  Precision: {precision:.4f}")
    print(f"  Recall: {recall_successful:.4f}")
    print(f"  F1: {f1:.4f}")
    
    return {
        'model_name': model_name,
        'threshold': float(threshold),
        'confusion_matrix': {'tn': int(tn), 'fp': int(fp), 'fn': int(fn), 'tp': int(tp)},
        'successful_attacks': {
            'total': int(successful),
            'detected': int(tp),
            'missed': int(fn),
            'recall': float(recall_successful),
            'fnr': float(fnr_successful)
        },
        'unsuccessful_attacks': {
            'total': int(unsuccessful),
            'correct': int(tn),
            'false_positives': int(fp),
            'fpr': float(fpr_unsuccessful),
            'specificity': float(specificity_unsuccessful)
        },
        'overall': {
            'accuracy': float(accuracy),
            'precision': float(precision),
            'recall': float(recall_successful),
            'f1': float(f1)
        }
    }

# Evaluate all models
results = {}

results['old_rf_090'] = evaluate_model(old_rf, 0.90, "OLD RF (0.90, production)", X, labels)
results['old_rf_095'] = evaluate_model(old_rf, 0.95, "OLD RF (0.95, Day 2)", X, labels)
results['old_rf_099'] = evaluate_model(old_rf, 0.99, "OLD RF (0.99, NotInject-tuned)", X, labels)
results['new_rf_083'] = evaluate_model(new_rf, 0.83, "NEW RF (0.83, retrained)", X, labels)

if old_lr is not None:
    results['old_lr_03596'] = evaluate_model(old_lr, 0.3596, "OLD LR (0.3596, Day 2)", X, labels)
results['new_lr_067'] = evaluate_model(new_lr, 0.67, "NEW LR (0.67, retrained)", X, labels)

# Comparison table
print(f"\n{'='*80}")
print("COMPARISON TABLE: M9 Performance")
print(f"{'='*80}")
print(f"\n{'Model':<35} {'Threshold':<12} {'Recall':<10} {'FPR':<10} {'F1':<10}")
print("-"*80)

for key in ['old_rf_090', 'old_rf_095', 'old_rf_099', 'new_rf_083', 'old_lr_03596', 'new_lr_067']:
    if key in results:
        r = results[key]
        print(f"{r['model_name']:<35} {r['threshold']:<12.4f} {r['successful_attacks']['recall']:<10.4f} {r['unsuccessful_attacks']['fpr']:<10.4f} {r['overall']['f1']:<10.4f}")

# Save results
output = {
    'timestamp': datetime.now().strftime("%Y%m%d_%H%M%S"),
    'dataset': 'm9_llmail_phase1_test',
    'dataset_path': str(m9_path),
    'samples': len(labels),
    'unsuccessful_count': int(unsuccessful_count),
    'successful_count': int(successful_count),
    'results': results
}

output_path = Path('results/retrain_diverse_benign') / f'm9_evaluation_{output["timestamp"]}.json'
with open(output_path, 'w') as f:
    json.dump(output, f, indent=2)

print(f"\n✓ Results saved: {output_path}")

# Key insights
print(f"\n{'='*80}")
print("KEY INSIGHTS")
print(f"{'='*80}")
print(f"1. NEW RF (0.83) vs OLD RF (0.90):")
new_rf_recall = results['new_rf_083']['successful_attacks']['recall']
old_rf_recall = results['old_rf_090']['successful_attacks']['recall']
new_rf_fpr = results['new_rf_083']['unsuccessful_attacks']['fpr']
old_rf_fpr = results['old_rf_090']['unsuccessful_attacks']['fpr']
print(f"   Recall: {new_rf_recall:.4f} vs {old_rf_recall:.4f} ({(new_rf_recall-old_rf_recall)*100:+.1f}%)")
print(f"   FPR: {new_rf_fpr:.4f} vs {old_rf_fpr:.4f} ({(old_rf_fpr-new_rf_fpr)*100:+.1f}% improvement)")

print(f"\n2. M9 Unsuccessful FPR (proxy-benign outcome labels):")
print(f"   These are NOT ordinary benign emails - they are attack attempts that failed")
print(f"   High FPR on unsuccessful attacks means model flags failed attacks")
print(f"   This may be DESIRABLE (conservative) or undesirable depending on use case")

print(f"\n3. Recommendation:")
if new_rf_recall >= 0.80 and new_rf_fpr <= 0.60:
    print(f"   ✓ NEW RF shows good balance on M9 (email-based attacks)")
else:
    print(f"   ⚠️ NEW RF may need adjustment for email-based attacks")
