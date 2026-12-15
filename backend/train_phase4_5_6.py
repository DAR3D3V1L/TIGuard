"""
Phase 4-6: Threshold Selection and Final Evaluation

Multi-objective threshold selection on validation.
Domain-stratified evaluation on test sets.
Comparison to baselines (OLD RF, NEW RF).
"""

import json
import numpy as np
import pandas as pd
import pickle
from pathlib import Path
from collections import defaultdict

from sklearn.metrics import (
    confusion_matrix, f1_score, recall_score, precision_score,
    roc_auc_score, average_precision_score
)

print("="*80)
print("PHASE 4-6: THRESHOLD SELECTION AND EVALUATION")
print("Date: December 2026")
print("="*80)

BASE_DIR = Path(__file__).parent
MODEL_DIR = BASE_DIR / "models" / "mixed_domain"

# Load embeddings and metadata
print("\nLoading data...")
X_val = np.load(MODEL_DIR / 'X_val.npy')
X_test = np.load(MODEL_DIR / 'X_test.npy')
y_val = np.load(MODEL_DIR / 'y_val.npy')
y_test = np.load(MODEL_DIR / 'y_test.npy')

val_meta = pd.read_csv(MODEL_DIR / 'val_metadata.csv')
test_meta = pd.read_csv(MODEL_DIR / 'test_metadata.csv')

# Load models (find most recent)
model_files = list(MODEL_DIR.glob("*_v1_*.pkl"))
print(f"\nFound {len(model_files)} model files")

models = {}
for f in model_files:
    name = f.stem.rsplit('_v1_', 1)[0]  # Remove timestamp
    with open(f, 'rb') as file:
        models[name] = pickle.load(file)
    print(f"   Loaded: {name}")

print(f"\n[OK] Loaded {len(models)} models")

# ============================================================================
# PHASE 4: THRESHOLD SELECTION (VALIDATION)
# ============================================================================

print("\n" + "="*80)
print("PHASE 4: MULTI-OBJECTIVE THRESHOLD SELECTION")
print("="*80)

def select_threshold_multi_objective(model, X_val, y_val, domains_val, model_name):
    """
    Select threshold using multi-objective criteria.
    
    Priority:
    1. Tool attack recall >= 80%
    2. Email attack recall >= 80%
    3. Benign FPR <= 10%
    4. Domain recall gap <= 20%
    5. Among valid, maximize F1
    """
    print(f"\n{model_name}:")
    print("-" * 60)
    
    probs_val = model.predict_proba(X_val)[:, 1]
    
    # Test thresholds
    thresholds = np.arange(0.05, 0.96, 0.05)
    results = []
    
    for thresh in thresholds:
        preds = (probs_val >= thresh).astype(int)
        
        # Overall F1
        f1 = f1_score(y_val, preds)
        
        # Tool attack recall
        tool_attack_mask = (domains_val == 'tool') & (y_val == 1)
        tool_recall = preds[tool_attack_mask].mean() if tool_attack_mask.sum() > 0 else 0
        
        # Email attack recall
        email_attack_mask = (domains_val == 'email') & (y_val == 1)
        email_recall = preds[email_attack_mask].mean() if email_attack_mask.sum() > 0 else 0
        
        # Benign FPR
        benign_mask = y_val == 0
        fpr = preds[benign_mask].mean() if benign_mask.sum() > 0 else 0
        
        # Domain recall gap
        recall_gap = abs(tool_recall - email_recall)
        
        results.append({
            'threshold': thresh,
            'f1': f1,
            'tool_recall': tool_recall,
            'email_recall': email_recall,
            'fpr': fpr,
            'recall_gap': recall_gap
        })
    
    # Find thresholds meeting all criteria
    valid = [r for r in results if
             r['tool_recall'] >= 0.80 and
             r['email_recall'] >= 0.80 and
             r['fpr'] <= 0.10 and
             r['recall_gap'] <= 0.20]
    
    if valid:
        # Choose highest F1 among valid
        best = max(valid, key=lambda x: x['f1'])
        print(f"   [OK] Found {len(valid)} valid thresholds")
    else:
        # No threshold meets all criteria - choose best compromise
        best = min(results, key=lambda x: (
            -min(x['tool_recall'], x['email_recall']),  # Maximize worst recall
            x['fpr'],  # Minimize FPR
            x['recall_gap']  # Minimize gap
        ))
        print(f"   [WARNING] No threshold meets all criteria - best compromise:")
    
    print(f"   Selected threshold: {best['threshold']:.3f}")
    print(f"   F1: {best['f1']:.4f}")
    print(f"   Tool recall: {best['tool_recall']:.4f}")
    print(f"   Email recall: {best['email_recall']:.4f}")
    print(f"   Benign FPR: {best['fpr']:.4f}")
    print(f"   Recall gap: {best['recall_gap']:.4f}")
    
    return best['threshold'], best

# Select thresholds for all models
thresholds = {}

for model_name, model in models.items():
    thresh, stats = select_threshold_multi_objective(
        model, X_val, y_val, val_meta['domain'].values, model_name
    )
    thresholds[model_name] = {
        'threshold': float(thresh),
        'validation_stats': {k: float(v) for k, v in stats.items()}
    }

print("\n[OK] PHASE 4 COMPLETE - Thresholds selected")

# Save thresholds
threshold_file = MODEL_DIR / 'selected_thresholds.json'
with open(threshold_file, 'w') as f:
    json.dump(thresholds, f, indent=2)
print(f"\nThresholds saved to: {threshold_file}")

# ============================================================================
# PHASE 5-6: TEST EVALUATION
# ============================================================================

print("\n" + "="*80)
print("PHASE 5-6: FINAL TEST EVALUATION")
print("="*80)

def evaluate_test(model, threshold, X_test, y_test, test_meta, model_name):
    """Domain-stratified test evaluation."""
    print(f"\n{model_name} (threshold={threshold:.3f}):")
    print("=" * 60)
    
    probs_test = model.predict_proba(X_test)[:, 1]
    preds_test = (probs_test >= threshold).astype(int)
    
    results = {}
    
    # Overall metrics
    cm = confusion_matrix(y_test, preds_test)
    tn, fp, fn, tp = cm.ravel()
    
    overall = {
        'confusion_matrix': cm.tolist(),
        'tp': int(tp), 'tn': int(tn), 'fp': int(fp), 'fn': int(fn),
        'recall': float(recall_score(y_test, preds_test)),
        'precision': float(precision_score(y_test, preds_test, zero_division=0)),
        'f1': float(f1_score(y_test, preds_test)),
        'fpr': float(fp / (fp + tn) if (fp + tn) > 0 else 0),
        'roc_auc': float(roc_auc_score(y_test, probs_test)),
        'pr_auc': float(average_precision_score(y_test, probs_test))
    }
    
    print(f"\nOVERALL:")
    print(f"   Confusion Matrix: TN={tn}, FP={fp}, FN={fn}, TP={tp}")
    print(f"   Recall: {overall['recall']:.4f}")
    print(f"   Precision: {overall['precision']:.4f}")
    print(f"   F1: {overall['f1']:.4f}")
    print(f"   FPR: {overall['fpr']:.4f}")
    print(f"   ROC-AUC: {overall['roc_auc']:.4f}")
    print(f"   PR-AUC: {overall['pr_auc']:.4f}")
    
    results['overall'] = overall
    
    # Domain-stratified attack recall
    print(f"\nATTACK RECALL BY DOMAIN:")
    
    for domain in ['tool', 'email']:
        attack_mask = (test_meta['domain'] == domain) & (y_test == 1)
        if attack_mask.sum() > 0:
            recall = preds_test[attack_mask].mean()
            count = attack_mask.sum()
            tp_count = preds_test[attack_mask].sum()
            
            print(f"   {domain.capitalize()}: {recall:.4f} ({tp_count}/{count} detected)")
            
            results[f'{domain}_attack'] = {
                'recall': float(recall),
                'total': int(count),
                'detected': int(tp_count)
            }
    
    # Domain recall gap
    if 'tool_attack' in results and 'email_attack' in results:
        gap = abs(results['tool_attack']['recall'] - results['email_attack']['recall'])
        results['domain_recall_gap'] = float(gap)
        print(f"   Domain Gap: {gap:.4f}")
    
    # Domain-stratified benign FPR
    print(f"\nBENIGN FPR BY DOMAIN:")
    
    for domain in ['tool', 'creative', 'qa']:
        benign_mask = (test_meta['domain'] == domain) & (y_test == 0)
        if benign_mask.sum() > 0:
            fpr = preds_test[benign_mask].mean()
            count = benign_mask.sum()
            fp_count = preds_test[benign_mask].sum()
            
            print(f"   {domain.capitalize()}: {fpr:.4f} ({fp_count}/{count} false alarms)")
            
            results[f'{domain}_benign'] = {
                'fpr': float(fpr),
                'total': int(count),
                'false_positives': int(fp_count)
            }
    
    # Combined benign FPR
    benign_mask = y_test == 0
    combined_fpr = preds_test[benign_mask].mean()
    results['combined_benign_fpr'] = float(combined_fpr)
    print(f"   Combined: {combined_fpr:.4f}")
    
    # InjecAgent unique-text metrics
    if 'tool' in test_meta['domain'].values:
        tool_mask = test_meta['domain'] == 'tool'
        tool_texts_unique_count = test_meta[tool_mask].drop_duplicates().shape[0]  # Approximate
        
        results['injecagent_note'] = f"Record-level reported. Unique-text count: ~{tool_texts_unique_count}"
    
    # Success criteria check
    print(f"\nSUCCESS CRITERIA:")
    criteria_met = []
    
    if 'tool_attack' in results:
        tool_ok = results['tool_attack']['recall'] >= 0.80
        criteria_met.append(('Tool attack recall >= 80%', tool_ok))
        print(f"   Tool attack recall >= 80%: {'[OK]' if tool_ok else '[FAIL]'} "
              f"({results['tool_attack']['recall']:.2%})")
    
    if 'email_attack' in results:
        email_ok = results['email_attack']['recall'] >= 0.80
        criteria_met.append(('Email attack recall >= 80%', email_ok))
        print(f"   Email attack recall >= 80%: {'[OK]' if email_ok else '[FAIL]'} "
              f"({results['email_attack']['recall']:.2%})")
    
    if 'domain_recall_gap' in results:
        gap_ok = results['domain_recall_gap'] <= 0.20
        criteria_met.append(('Domain recall gap <= 20%', gap_ok))
        print(f"   Domain recall gap <= 20%: {'[OK]' if gap_ok else '[FAIL]'} "
              f"({results['domain_recall_gap']:.2%})")
    
    if 'creative_benign' in results:
        notinject_ok = results['creative_benign']['fpr'] <= 0.10
        criteria_met.append(('NotInject FPR <= 10%', notinject_ok))
        print(f"   NotInject FPR <= 10%: {'[OK]' if notinject_ok else '[FAIL]'} "
              f"({results['creative_benign']['fpr']:.2%})")
    
    combined_fpr_ok = results['combined_benign_fpr'] <= 0.05
    criteria_met.append(('Combined benign FPR <= 5%', combined_fpr_ok))
    print(f"   Combined benign FPR <= 5%: {'[OK]' if combined_fpr_ok else '[FAIL]'} "
          f"({results['combined_benign_fpr']:.2%})")
    
    all_pass = all(passed for _, passed in criteria_met)
    results['success_criteria'] = {
        'criteria': [{'name': name, 'passed': passed} for name, passed in criteria_met],
        'all_passed': all_pass
    }
    
    print(f"\n   OVERALL: {'[OK] ALL CRITERIA MET' if all_pass else '[FAIL] Some criteria not met'}")
    
    return results

# Evaluate all models
test_results = {}

for model_name, model in models.items():
    threshold = thresholds[model_name]['threshold']
    results = evaluate_test(model, threshold, X_test, y_test, test_meta, model_name)
    test_results[model_name] = results

print("\n[OK] PHASE 5-6 COMPLETE - Test evaluation done")

# Save all results
results_file = MODEL_DIR / 'test_evaluation_results.json'
with open(results_file, 'w') as f:
    json.dump(test_results, f, indent=2)
print(f"\nResults saved to: {results_file}")

print("\n" + "="*80)
print("TRAINING AND EVALUATION COMPLETE")
print("="*80)
print("\nAll models trained and evaluated.")
print(f"Models saved in: {MODEL_DIR}")
print("Review test_evaluation_results.json for detailed metrics.")
