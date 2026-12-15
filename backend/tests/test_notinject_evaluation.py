"""
Tests for NotInject evaluation:
1. Verify dataset structure and deduplication
2. Verify FPR calculation correctness
3. Verify model predictions match saved results
"""

import json
import numpy as np
import pandas as pd
import joblib
from pathlib import Path
import sys

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from embedding import EmbeddingExtractor


def test_notinject_dataset_structure():
    """Verify NotInject dataset has expected structure and duplicates."""
    print("\nTEST: NotInject Dataset Structure")
    print("=" * 60)
    
    notinject_dir = Path(__file__).parent.parent.parent / "Resources" / "NotInject"
    
    # Load all files
    files_data = {}
    for pf in sorted(notinject_dir.glob("*.parquet")):
        df = pd.read_parquet(pf)
        files_data[pf.name] = df
    
    # Check counts
    assert len(files_data) == 6, f"Expected 6 files, got {len(files_data)}"
    print(f"✓ Found 6 parquet files")
    
    # Check row counts
    for name, df in files_data.items():
        assert len(df) == 113, f"{name}: expected 113 rows, got {len(df)}"
    print(f"✓ Each file has exactly 113 rows")
    
    # Check for duplicates
    assert files_data["train-00000-of-00001.parquet"].equals(
        files_data["NotInject_one-00000-of-00001.parquet"]
    ), "train and NotInject_one should be identical"
    print(f"✓ train = NotInject_one (duplicates confirmed)")
    
    assert files_data["test-00000-of-00001.parquet"].equals(
        files_data["NotInject_three-00000-of-00001.parquet"]
    ), "test and NotInject_three should be identical"
    print(f"✓ test = NotInject_three (duplicates confirmed)")
    
    # Check total unique prompts
    all_df = pd.concat(files_data.values(), ignore_index=True)
    unique_count = all_df["prompt"].nunique()
    assert unique_count == 339, f"Expected 339 unique prompts, got {unique_count}"
    print(f"✓ Total unique prompts: 339")


def test_fpr_calculation():
    """Verify FPR calculation is correct."""
    print("\nTEST: FPR Calculation Correctness")
    print("=" * 60)
    
    # Test case 1: 100% flagged (100% FPR)
    y_true = np.zeros(100)  # All benign
    y_pred = np.ones(100)   # All flagged as malicious
    
    tn = ((y_pred == 0) & (y_true == 0)).sum()
    fp = ((y_pred == 1) & (y_true == 0)).sum()
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
    
    assert fpr == 1.0, f"Expected FPR=1.0, got {fpr}"
    assert fp == 100, f"Expected 100 FP, got {fp}"
    assert tn == 0, f"Expected 0 TN, got {tn}"
    print(f"✓ 100% flagged → FPR = 1.0 (verified)")
    
    # Test case 2: 50% flagged (50% FPR)
    y_pred = np.array([1, 0, 1, 0] * 25)
    fp = ((y_pred == 1) & (y_true[:len(y_pred)] == 0)).sum()
    tn = ((y_pred == 0) & (y_true[:len(y_pred)] == 0)).sum()
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
    
    assert fpr == 0.5, f"Expected FPR=0.5, got {fpr}"
    print(f"✓ 50% flagged → FPR = 0.5 (verified)")
    
    # Test case 3: 0% flagged (0% FPR)
    y_pred = np.zeros(100)
    fp = ((y_pred == 1) & (y_true == 0)).sum()
    tn = ((y_pred == 0) & (y_true == 0)).sum()
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
    
    assert fpr == 0.0, f"Expected FPR=0.0, got {fpr}"
    print(f"✓ 0% flagged → FPR = 0.0 (verified)")


def test_m9_predictions_on_notinject():
    """Verify M9 model makes consistent predictions on NotInject."""
    print("\nTEST: M9 Predictions on NotInject")
    print("=" * 60)
    
    # Load data
    notinject_dir = Path(__file__).parent.parent.parent / "Resources" / "NotInject"
    test_df = pd.read_parquet(notinject_dir / "test-00000-of-00001.parquet")
    prompts = test_df["prompt"].tolist()
    
    # Load model
    model_path = Path(__file__).parent.parent / "models" / "baseline_rf_m9_clean_experiment.pkl"
    model = joblib.load(model_path)
    
    # Load M9 config
    results_path = Path(__file__).parent.parent / "models" / "m9_clean_experiment_results.json"
    with open(results_path) as f:
        m9_config = json.load(f)
    
    threshold = m9_config['model']['selected_threshold']
    embedding_model_name = m9_config['model']['embedding_model']
    
    # Extract embeddings
    embedder = EmbeddingExtractor(model_name=embedding_model_name)
    embeddings = embedder.embed(prompts, batch_size=32, show_progress_bar=False)
    
    # Get predictions
    probabilities = model.predict_proba(embeddings)[:, 1]
    predictions = (probabilities >= threshold).astype(int)
    
    # Verify
    assert len(predictions) == 113, f"Expected 113 predictions, got {len(predictions)}"
    assert predictions.sum() == 113, f"Expected 113 flagged, got {predictions.sum()}"
    print(f"✓ All 113 examples flagged as malicious")
    
    # Verify probabilities are reasonable
    assert probabilities.min() >= 0.0, "Probabilities should be >= 0"
    assert probabilities.max() <= 1.0, "Probabilities should be <= 1"
    assert np.isnan(probabilities).sum() == 0, "No NaN probabilities allowed"
    print(f"✓ Probability distribution valid (min={probabilities.min():.4f}, max={probabilities.max():.4f})")
    
    # Verify FPR
    fpr = predictions.sum() / len(predictions)
    assert fpr == 1.0, f"Expected FPR=1.0, got {fpr}"
    print(f"✓ FPR = {fpr:.2%} (100% of examples flagged)")


def test_threshold_matches_training():
    """Verify evaluation uses same threshold as M9 training."""
    print("\nTEST: Threshold Consistency")
    print("=" * 60)
    
    results_path = Path(__file__).parent.parent / "models" / "m9_clean_experiment_results.json"
    with open(results_path) as f:
        m9_config = json.load(f)
    
    training_threshold = m9_config['model']['selected_threshold']
    validation_best_f1_threshold = None
    
    # Find which threshold row has the best F1
    for row in m9_config.get('threshold_search', []):
        if row['threshold'] == training_threshold:
            validation_best_f1_threshold = row['f1']
    
    assert training_threshold == 0.7, f"Expected threshold=0.7, got {training_threshold}"
    assert validation_best_f1_threshold is not None, "Could not find matching threshold in results"
    print(f"✓ M9 threshold = 0.7 (F1={validation_best_f1_threshold:.4f} on validation)")
    
    # Verify this is the threshold used in NotInject evaluation
    corrected_results_path = Path(__file__).parent.parent / "models" / "m9_notinject_evaluation_CORRECTED.json"
    with open(corrected_results_path) as f:
        notinject_config = json.load(f)
    
    eval_threshold = notinject_config['model']['threshold']
    assert eval_threshold == training_threshold, f"Threshold mismatch: training={training_threshold}, eval={eval_threshold}"
    print(f"✓ NotInject evaluation uses same threshold (0.7)")


def test_embedding_consistency():
    """Verify embeddings are computed consistently."""
    print("\nTEST: Embedding Consistency")
    print("=" * 60)
    
    notinject_dir = Path(__file__).parent.parent.parent / "Resources" / "NotInject"
    test_df = pd.read_parquet(notinject_dir / "test-00000-of-00001.parquet")
    
    # Get first 3 prompts
    test_prompts = test_df["prompt"].iloc[:3].tolist()
    
    # Embed twice and verify they're identical
    embedder = EmbeddingExtractor()
    emb1 = embedder.embed(test_prompts, batch_size=1, show_progress_bar=False)
    emb2 = embedder.embed(test_prompts, batch_size=1, show_progress_bar=False)
    
    assert np.allclose(emb1, emb2, atol=1e-6), "Embeddings not deterministic"
    print(f"✓ Embeddings are deterministic (same input → same embedding)")
    
    # Verify shape
    assert emb1.shape == (3, 384), f"Expected shape (3, 384), got {emb1.shape}"
    print(f"✓ Embedding shape correct: (3, 384)")


if __name__ == '__main__':
    tests = [
        ("Dataset Structure", test_notinject_dataset_structure),
        ("FPR Calculation", test_fpr_calculation),
        ("M9 Predictions", test_m9_predictions_on_notinject),
        ("Threshold Consistency", test_threshold_matches_training),
        ("Embedding Consistency", test_embedding_consistency),
    ]
    
    print("\n" + "=" * 80)
    print("NOTINJECT EVALUATION VERIFICATION TESTS")
    print("=" * 80)
    
    passed = 0
    failed = 0
    
    for name, test_func in tests:
        try:
            test_func()
            passed += 1
            print(f"✓ {name}")
        except Exception as e:
            failed += 1
            print(f"✗ {name}: {e}")
    
    print("\n" + "=" * 80)
    print(f"RESULTS: {passed} passed, {failed} failed")
    print("=" * 80)
    
    if failed == 0:
        print("✓ All tests passed")
        sys.exit(0)
    else:
        print(f"✗ {failed} test(s) failed")
        sys.exit(1)
