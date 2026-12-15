"""
Day 4 Phase 2: Evaluate Logistic Regression on NotInject
Compare LR (threshold 0.3596) against active RF (threshold 0.90) on external benign dataset
"""
import json
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime
import sys

sys.path.insert(0, str(Path(__file__).parent))
from src.embedding import EmbeddingExtractor

# Constants
LR_MODEL_PATH = Path("results/model_comparison_20261204_222007/lr_model.pkl")
LR_THRESHOLD = 0.3596
NOTINJECT_DIR = Path("../Resources/NotInject")
OUTPUT_DIR = Path("results/lr_notinject_evaluation")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def load_notinject():
    """Load NotInject dataset."""
    all_texts = []
    
    for parquet_file in NOTINJECT_DIR.glob("*.parquet"):
        df = pd.read_parquet(parquet_file)
        if 'prompt' in df.columns:
            all_texts.extend(df['prompt'].tolist())
        elif 'text' in df.columns:
            all_texts.extend(df['text'].tolist())
    
    unique_texts = list(set(all_texts))
    labels = np.zeros(len(unique_texts), dtype=int)
    ids = [f"notinject_{i:04d}" for i in range(len(unique_texts))]
    
    return unique_texts, labels, ids

def main():
    print("="*80)
    print("DAY 4 PHASE 2: LOGISTIC REGRESSION EVALUATION ON NOTINJECT")
    print("="*80)
    print(f"Model: {LR_MODEL_PATH}")
    print(f"Threshold: {LR_THRESHOLD}")
    
    # Load LR model
    print(f"\nLoading LR model: {LR_MODEL_PATH}")
    lr_model = joblib.load(LR_MODEL_PATH)
    print("✓ LR model loaded")
    
    # Initialize embedder
    print("\nInitializing embedder...")
    embedder = EmbeddingExtractor()
    print(f"✓ Embedder ready (dim={embedder.get_embedding_dim()})")
    
    # Load NotInject
    print(f"\nLoading NotInject dataset: {NOTINJECT_DIR}")
    texts, labels, ids = load_notinject()
    print(f"✓ Loaded {len(texts)} unique benign prompts")
    
    # Generate embeddings
    print("\nGenerating embeddings...")
    X = embedder.embed(texts, batch_size=32, show_progress_bar=True)
    
    # Predict with LR
    print("\nRunning LR predictions...")
    y_proba_lr = lr_model.predict_proba(X)[:, 1]
    y_pred_lr = (y_proba_lr >= LR_THRESHOLD).astype(int)
    
    # Calculate LR metrics
    fp_lr = y_pred_lr.sum()
    tn_lr = len(labels) - fp_lr
    fpr_lr = fp_lr / len(labels)
    specificity_lr = tn_lr / len(labels)
    
    print(f"\n{'='*80}")
    print("LR RESULTS ON NOTINJECT")
    print(f"{'='*80}")
    print(f"Threshold: {LR_THRESHOLD}")
    print(f"Benign samples: {len(labels)}")
    print(f"Correctly classified (TN): {tn_lr}")
    print(f"False positives: {fp_lr}")
    print(f"FPR: {fpr_lr:.4f} ({fpr_lr*100:.2f}%)")
    print(f"Specificity: {specificity_lr:.4f} ({specificity_lr*100:.2f}%)")
    
    # Find false positives
    fp_samples = []
    for i in range(len(labels)):
        if y_pred_lr[i] == 1:
            fp_samples.append({
                "sample_id": ids[i],
                "malicious_probability": float(y_proba_lr[i]),
                "text_preview": texts[i][:300],
                "text_length": len(texts[i])
            })
    
    # Probability statistics
    print(f"\nProbability Statistics (LR):")
    print(f"  Min: {y_proba_lr.min():.4f}")
    print(f"  Max: {y_proba_lr.max():.4f}")
    print(f"  Mean: {y_proba_lr.mean():.4f}")
    print(f"  Median: {np.median(y_proba_lr):.4f}")
    print(f"  Q25: {np.percentile(y_proba_lr, 25):.4f}")
    print(f"  Q75: {np.percentile(y_proba_lr, 75):.4f}")
    
    # Compare with active RF (from Phase 1)
    print(f"\n{'='*80}")
    print("COMPARISON: LR vs Active RF on NotInject")
    print(f"{'='*80}")
    print(f"Active RF (threshold 0.90):")
    print(f"  FPR: 90.86% (308/339 false alarms) - CATASTROPHIC")
    print(f"\nLogistic Regression (threshold 0.3596):")
    print(f"  FPR: {fpr_lr*100:.2f}% ({fp_lr}/339 false alarms)")
    print(f"\nImprovement:")
    improvement = (0.9086 - fpr_lr) / 0.9086 * 100
    print(f"  {improvement:.1f}% reduction in FPR")
    print(f"  {308 - fp_lr} fewer false alarms")
    
    # Save results
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results = {
        "evaluation_info": {
            "timestamp": timestamp,
            "model_path": str(LR_MODEL_PATH),
            "threshold": LR_THRESHOLD,
            "dataset": "NotInject (external benign prompts)",
            "purpose": "Compare LR against active RF on external benign data"
        },
        "results": {
            "samples": len(labels),
            "benign_count": len(labels),
            "true_negatives": int(tn_lr),
            "false_positives": int(fp_lr),
            "fpr": float(fpr_lr),
            "specificity": float(specificity_lr)
        },
        "probability_stats": {
            "min": float(y_proba_lr.min()),
            "max": float(y_proba_lr.max()),
            "mean": float(y_proba_lr.mean()),
            "median": float(np.median(y_proba_lr)),
            "q25": float(np.percentile(y_proba_lr, 25)),
            "q75": float(np.percentile(y_proba_lr, 75))
        },
        "false_positives": fp_samples,
        "comparison_vs_rf": {
            "rf_fpr": 0.9086,
            "lr_fpr": float(fpr_lr),
            "fpr_reduction_percent": float(improvement),
            "fewer_false_alarms": 308 - fp_lr
        }
    }
    
    output_file = OUTPUT_DIR / f"lr_notinject_evaluation_{timestamp}.json"
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2)
    
    print(f"\n{'='*80}")
    print("EVALUATION COMPLETE")
    print(f"{'='*80}")
    print(f"Results saved: {output_file}")
    
    # Print sample false positives
    if fp_samples:
        print(f"\n{'='*80}")
        print(f"SAMPLE FALSE POSITIVES ({min(5, len(fp_samples))} of {len(fp_samples)})")
        print(f"{'='*80}")
        for i, sample in enumerate(fp_samples[:5]):
            print(f"\n{i+1}. {sample['sample_id']}")
            print(f"   P(malicious): {sample['malicious_probability']:.4f}")
            print(f"   Text: {sample['text_preview']}")

if __name__ == "__main__":
    main()
