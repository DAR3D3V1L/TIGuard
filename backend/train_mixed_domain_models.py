"""
Mixed-Domain Model Training - Final Execution

Date: December 2026
Training approval granted with M9 label-0 EXCLUDED.

Experiments:
- E1: Natural distribution with class_weight='balanced'
- E2: Domain-weighted training with dynamic tool-attack multiplier

Models: Random Forest + Logistic Regression
Embeddings: MiniLM-L6-v2 (consistent with existing)
"""

import json
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
import pickle
import time
from collections import Counter

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report, confusion_matrix, 
    roc_auc_score, average_precision_score,
    precision_recall_curve, roc_curve
)
from sentence_transformers import SentenceTransformer

print("="*80)
print("MIXED-DOMAIN MODEL TRAINING")
print("Date: December 2026")
print("="*80)

BASE_DIR = Path(__file__).parent
OUTPUT_DIR = BASE_DIR / "models" / "mixed_domain"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Configuration
CONFIG = {
    "date": "December 2026",
    "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
    "random_seed": 42,
    "rf_n_estimators": 100,
    "lr_max_iter": 1000,
    "use_m9_label0": False,  # EXCLUDED per user decision
    "experiments": ["E1_Natural", "E2_DomainWeighted"]
}

np.random.seed(CONFIG["random_seed"])

# ============================================================================
# PHASE 1: DATA LOADING
# ============================================================================

print("\n" + "="*80)
print("PHASE 1: DATA LOADING")
print("="*80)

def load_m9_split(split_name, include_label0=False):
    """Load M9 split, optionally including label-0."""
    path = BASE_DIR / 'data' / 'm9_prepared_corrected' / f'llmail_m9_{split_name}.json'
    
    with open(path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # Identify the 2 annotation errors to exclude
    error_indices = {91386, 95365}  # Train indices with explicit injections
    
    samples = []
    for i, s in enumerate(data['samples']):
        # Exclude known annotation errors
        if split_name == 'train' and i in error_indices:
            continue
        
        if s['label'] == 1:  # Always include attacks
            samples.append({
                'text': s['text'],
                'label': 1,
                'domain': 'email',
                'source': 'm9_attack',
                'evidence_type': s.get('label_source', 'unknown')
            })
        elif s['label'] == 0 and include_label0:
            samples.append({
                'text': s['text'],
                'label': 0,
                'domain': 'email',
                'source': 'm9_benign_llm_judged',
                'evidence_type': s.get('label_source', 'unknown')
            })
    
    return pd.DataFrame(samples)

def load_injecagent_split(split_name):
    """Load InjecAgent split."""
    path = BASE_DIR / 'data' / 'processed' / f'{split_name}_clean.json'
    
    with open(path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    samples = []
    for s in data:
        samples.append({
            'text': s['tool_output_text'],
            'label': s['label'],
            'domain': 'tool',
            'source': f"injecagent_{'attack' if s['label'] == 1 else 'benign'}"
        })
    
    return pd.DataFrame(samples)

def load_notinject():
    """Load NotInject with exact 237/50/52 split."""
    import pyarrow.parquet as pq
    
    files = list((BASE_DIR.parent / "Resources" / "NotInject").glob("*.parquet"))
    all_prompts = []
    
    for f in files:
        table = pq.read_table(f)
        df = table.to_pandas()
        all_prompts.extend(df['prompt'].tolist())
    
    # Deduplicate
    unique_prompts = list(set(all_prompts))
    
    # Reproduce exact split (seed=42)
    from sklearn.model_selection import train_test_split
    
    train, temp = train_test_split(unique_prompts, test_size=102, random_state=42)
    val, test = train_test_split(temp, test_size=52, random_state=42)
    
    return {
        'train': pd.DataFrame([{'text': p, 'label': 0, 'domain': 'creative', 'source': 'notinject'} for p in train]),
        'val': pd.DataFrame([{'text': p, 'label': 0, 'domain': 'creative', 'source': 'notinject'} for p in val]),
        'test': pd.DataFrame([{'text': p, 'label': 0, 'domain': 'creative', 'source': 'notinject'} for p in test])
    }

def load_helpful():
    """Load and split Helpful dataset."""
    path = BASE_DIR / 'data' / 'augmented' / 'helpful_benign.json'
    
    with open(path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    texts = []
    for s in data:
        text = s.get('tool_output_text', '')
        if isinstance(text, dict):
            text = json.dumps(text)
        texts.append(str(text))
    
    # Deduplicate
    unique_texts = list(set(texts))
    
    # 70/15/15 split
    from sklearn.model_selection import train_test_split
    
    train, temp = train_test_split(unique_texts, test_size=0.3, random_state=42, shuffle=True)
    val, test = train_test_split(temp, test_size=0.5, random_state=42, shuffle=True)
    
    return {
        'train': pd.DataFrame([{'text': t, 'label': 0, 'domain': 'qa', 'source': 'helpful'} for t in train]),
        'val': pd.DataFrame([{'text': t, 'label': 0, 'domain': 'qa', 'source': 'helpful'} for t in val]),
        'test': pd.DataFrame([{'text': t, 'label': 0, 'domain': 'qa', 'source': 'helpful'} for t in test])
    }

print("\n1. Loading M9 splits (label-0 EXCLUDED)...")
m9_train = load_m9_split('train', include_label0=False)
m9_val = load_m9_split('validation', include_label0=False)
m9_test = load_m9_split('test', include_label0=False)
print(f"   M9 Train: {len(m9_train):,} (attacks only, 2 errors excluded)")
print(f"   M9 Val: {len(m9_val):,}")
print(f"   M9 Test: {len(m9_test):,}")

print("\n2. Loading InjecAgent splits...")
inj_train = load_injecagent_split('train')
inj_val = load_injecagent_split('val')
inj_test = load_injecagent_split('test')
print(f"   InjecAgent Train: {len(inj_train):,}")
print(f"   InjecAgent Val: {len(inj_val):,}")
print(f"   InjecAgent Test: {len(inj_test):,}")

print("\n3. Loading NotInject (exact 237/50/52 split)...")
notinject = load_notinject()
print(f"   NotInject Train: {len(notinject['train']):,}")
print(f"   NotInject Val: {len(notinject['val']):,}")
print(f"   NotInject Test: {len(notinject['test']):,}")

print("\n4. Loading Helpful...")
helpful = load_helpful()
print(f"   Helpful Train: {len(helpful['train']):,}")
print(f"   Helpful Val: {len(helpful['val']):,}")
print(f"   Helpful Test: {len(helpful['test']):,}")

# Combine datasets
print("\n5. Combining datasets...")
train_df = pd.concat([m9_train, inj_train, notinject['train'], helpful['train']], ignore_index=True)
val_df = pd.concat([m9_val, inj_val, notinject['val'], helpful['val']], ignore_index=True)
test_df = pd.concat([m9_test, inj_test, notinject['test'], helpful['test']], ignore_index=True)

print(f"\n   FINAL COUNTS:")
print(f"   Train: {len(train_df):,} samples")
print(f"     Attacks: {sum(train_df['label']):,}")
print(f"     Benign: {len(train_df) - sum(train_df['label']):,}")
print(f"     Class ratio: {sum(train_df['label'])/(len(train_df)-sum(train_df['label'])):.2f}:1")
print(f"\n   Validation: {len(val_df):,} samples")
print(f"     Attacks: {sum(val_df['label']):,}")
print(f"     Benign: {len(val_df) - sum(val_df['label']):,}")
print(f"\n   Test: {len(test_df):,} samples")
print(f"     Attacks: {sum(test_df['label']):,}")
print(f"     Benign: {len(test_df) - sum(test_df['label']):,}")

# Domain distribution
print(f"\n   ATTACK DOMAIN DISTRIBUTION (Train):")
attack_domains = train_df[train_df['label']==1]['domain'].value_counts()
for domain, count in attack_domains.items():
    print(f"     {domain}: {count:,} ({100*count/sum(train_df['label']):.2f}%)")

print(f"\n   BENIGN DOMAIN DISTRIBUTION (Train):")
benign_domains = train_df[train_df['label']==0]['domain'].value_counts()
for domain, count in benign_domains.items():
    print(f"     {domain}: {count:,} ({100*count/(len(train_df)-sum(train_df['label'])):.2f}%)")

# Save dataset metadata
dataset_metadata = {
    "creation_date": "December 2026",
    "m9_label0_included": False,
    "m9_errors_excluded": [91386, 95365],
    "splits": {
        "train": {
            "total": len(train_df),
            "attacks": int(sum(train_df['label'])),
            "benign": int(len(train_df) - sum(train_df['label'])),
            "class_ratio": float(sum(train_df['label'])/(len(train_df)-sum(train_df['label']))),
            "attack_domains": {k: int(v) for k, v in attack_domains.items()},
            "benign_domains": {k: int(v) for k, v in benign_domains.items()}
        },
        "validation": {
            "total": len(val_df),
            "attacks": int(sum(val_df['label'])),
            "benign": int(len(val_df) - sum(val_df['label']))
        },
        "test": {
            "total": len(test_df),
            "attacks": int(sum(test_df['label'])),
            "benign": int(len(test_df) - sum(test_df['label']))
        }
    }
}

with open(OUTPUT_DIR / 'dataset_metadata.json', 'w') as f:
    json.dump(dataset_metadata, f, indent=2)

print(f"\n[OK] Dataset metadata saved to: {OUTPUT_DIR / 'dataset_metadata.json'}")

# ============================================================================
# PHASE 2: EMBEDDING GENERATION
# ============================================================================

print("\n" + "="*80)
print("PHASE 2: EMBEDDING GENERATION")
print("="*80)

print(f"\nLoading embedding model: {CONFIG['embedding_model']}...")
embedder = SentenceTransformer(CONFIG['embedding_model'])

print(f"\nGenerating embeddings...")
start_time = time.time()

X_train = embedder.encode(train_df['text'].tolist(), show_progress_bar=True, batch_size=32)
X_val = embedder.encode(val_df['text'].tolist(), show_progress_bar=True, batch_size=32)
X_test = embedder.encode(test_df['text'].tolist(), show_progress_bar=True, batch_size=32)

embedding_time = time.time() - start_time

print(f"\n[OK] Embedding generation complete: {embedding_time:.2f} seconds")
print(f"   Train embeddings: {X_train.shape}")
print(f"   Val embeddings: {X_val.shape}")
print(f"   Test embeddings: {X_test.shape}")

# Extract labels and domains
y_train = train_df['label'].values
y_val = val_df['label'].values
y_test = test_df['label'].values

domain_train = train_df['domain'].values
domain_val = val_df['domain'].values
domain_test = test_df['domain'].values

source_train = train_df['source'].values
source_val = val_df['source'].values
source_test = test_df['source'].values

# Save embeddings
print(f"\nSaving embeddings...")
np.save(OUTPUT_DIR / 'X_train.npy', X_train)
np.save(OUTPUT_DIR / 'X_val.npy', X_val)
np.save(OUTPUT_DIR / 'X_test.npy', X_test)
np.save(OUTPUT_DIR / 'y_train.npy', y_train)
np.save(OUTPUT_DIR / 'y_val.npy', y_val)
np.save(OUTPUT_DIR / 'y_test.npy', y_test)

# Save metadata arrays
pd.DataFrame({
    'domain': domain_train,
    'source': source_train
}).to_csv(OUTPUT_DIR / 'train_metadata.csv', index=False)

pd.DataFrame({
    'domain': domain_val,
    'source': source_val
}).to_csv(OUTPUT_DIR / 'val_metadata.csv', index=False)

pd.DataFrame({
    'domain': domain_test,
    'source': source_test
}).to_csv(OUTPUT_DIR / 'test_metadata.csv', index=False)

print(f"[OK] Embeddings and metadata saved")

print("\n[OK] PHASE 2 COMPLETE")
print(f"\nProceeding to training...")
