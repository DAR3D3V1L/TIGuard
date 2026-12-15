"""
Phase 3-6: Model Training, Threshold Selection, and Evaluation

Continues from saved embeddings.
Trains E1 (Natural) and E2 (Domain-Weighted) with RF + LR.
"""

import json
import numpy as np
import pandas as pd
import pickle
import time
from pathlib import Path
from datetime import datetime
from collections import Counter

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_auc_score, average_precision_score,
    precision_recall_curve, f1_score, recall_score, precision_score
)

print("="*80)
print("PHASE 3-6: TRAINING, THRESHOLD SELECTION, AND EVALUATION")
print("Date: December 2026")
print("="*80)

BASE_DIR = Path(__file__).parent
MODEL_DIR = BASE_DIR / "models" / "mixed_domain"

# Load embeddings
print("\nLoading embeddings...")
X_train = np.load(MODEL_DIR / 'X_train.npy')
X_val = np.load(MODEL_DIR / 'X_val.npy')
X_test = np.load(MODEL_DIR / 'X_test.npy')

y_train = np.load(MODEL_DIR / 'y_train.npy')
y_val = np.load(MODEL_DIR / 'y_val.npy')
y_test = np.load(MODEL_DIR / 'y_test.npy')

train_meta = pd.read_csv(MODEL_DIR / 'train_metadata.csv')
val_meta = pd.read_csv(MODEL_DIR / 'val_metadata.csv')
test_meta = pd.read_csv(MODEL_DIR / 'test_metadata.csv')

print(f"[OK] Loaded embeddings: {X_train.shape}, {X_val.shape}, {X_test.shape}")

# ============================================================================
# PHASE 3: MODEL TRAINING
# ============================================================================

print("\n" + "="*80)
print("PHASE 3: MODEL TRAINING")
print("="*80)

results = {}

# ----------------------------------------------------------------------------
# EXPERIMENT 1: NATURAL DISTRIBUTION
# ----------------------------------------------------------------------------

print("\n" + "-"*80)
print("EXPERIMENT 1: NATURAL DISTRIBUTION")
print("-"*80)

print("\n1. Training Random Forest (Natural)...")
start = time.time()
rf_natural = RandomForestClassifier(
    n_estimators=100,
    class_weight='balanced',
    random_state=42,
    n_jobs=-1
)
rf_natural.fit(X_train, y_train)
rf_natural_time = time.time() - start

print(f"   Training time: {rf_natural_time:.2f}s")

print("\n2. Training Logistic Regression (Natural)...")
start = time.time()
lr_natural = LogisticRegression(
    class_weight='balanced',
    max_iter=1000,
    random_state=42,
    n_jobs=-1
)
lr_natural.fit(X_train, y_train)
lr_natural_time = time.time() - start

print(f"   Training time: {lr_natural_time:.2f}s")

results['E1_Natural'] = {
    'rf': {'model': rf_natural, 'train_time': rf_natural_time},
    'lr': {'model': lr_natural, 'train_time': lr_natural_time}
}

# ----------------------------------------------------------------------------
# EXPERIMENT 2: DOMAIN-WEIGHTED
# ----------------------------------------------------------------------------

print("\n" + "-"*80)
print("EXPERIMENT 2: DOMAIN-WEIGHTED TRAINING")
print("-"*80)

# Calculate domain weights
n_email_attacks = sum((train_meta['domain'] == 'email') & (y_train == 1))
n_tool_attacks = sum((train_meta['domain'] == 'tool') & (y_train == 1))
domain_multiplier = n_email_attacks / n_tool_attacks

print(f"\n   Email attacks: {n_email_attacks:,}")
print(f"   Tool attacks: {n_tool_attacks:,}")
print(f"   Domain multiplier (tool upweight): {domain_multiplier:.2f}x")

# Compute class weights
class_weights_dict = compute_class_weight('balanced', classes=np.array([0, 1]), y=y_train)
class_weights = {0: class_weights_dict[0], 1: class_weights_dict[1]}

print(f"   Class weights: {class_weights}")

# Compute sample weights
sample_weights = np.ones(len(y_train))

for i in range(len(y_train)):
    label = y_train[i]
    domain = train_meta['domain'].iloc[i]
    
    # Apply class weight
    sample_weights[i] = class_weights[label]
    
    # For tool attacks, multiply by domain weight
    if label == 1 and domain == 'tool':
        sample_weights[i] *= domain_multiplier

print(f"   Sample weights: min={sample_weights.min():.3f}, max={sample_weights.max():.3f}, "
      f"mean={sample_weights.mean():.3f}")

print("\n1. Training Random Forest (Domain-Weighted)...")
start = time.time()
rf_weighted = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)
rf_weighted.fit(X_train, y_train, sample_weight=sample_weights)
rf_weighted_time = time.time() - start

print(f"   Training time: {rf_weighted_time:.2f}s")

print("\n2. Training Logistic Regression (Domain-Weighted)...")
start = time.time()
lr_weighted = LogisticRegression(
    max_iter=1000,
    random_state=42,
    n_jobs=-1
)
lr_weighted.fit(X_train, y_train, sample_weight=sample_weights)
lr_weighted_time = time.time() - start

print(f"   Training time: {lr_weighted_time:.2f}s")

results['E2_DomainWeighted'] = {
    'rf': {'model': rf_weighted, 'train_time': rf_weighted_time},
    'lr': {'model': lr_weighted, 'train_time': lr_weighted_time},
    'domain_multiplier': float(domain_multiplier),
    'sample_weights_stats': {
        'min': float(sample_weights.min()),
        'max': float(sample_weights.max()),
        'mean': float(sample_weights.mean())
    }
}

print("\n[OK] PHASE 3 COMPLETE - All models trained")

# Save models
print("\nSaving models...")
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

for exp_name, exp_results in results.items():
    for model_type, model_data in exp_results.items():
        if model_type in ['rf', 'lr']:
            model_filename = f"{model_type}_{exp_name.lower()}_v1_{timestamp}.pkl"
            model_path = MODEL_DIR / model_filename
            
            with open(model_path, 'wb') as f:
                pickle.dump(model_data['model'], f)
            
            print(f"   Saved: {model_filename}")

print("\n[OK] Models saved")
print("\nProceeding to threshold selection...")
