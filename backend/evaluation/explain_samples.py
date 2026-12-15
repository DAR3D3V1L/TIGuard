#!/usr/bin/env python3
"""
SHAP Per-Sample Explanation Script - Research Objective 3

Purpose:
    Generate TreeSHAP explanations for individual samples to understand
    which embedding dimensions influenced the classifier's decision.

Usage:
    # Explain samples by ID from test set
    python explain_samples.py --sample-ids sample_123 sample_456 --output explanations.json
    
    # Explain raw text inputs
    python explain_samples.py --text "Your text here" --output explanation.json
    
    # Batch mode from file
    python explain_samples.py --input-file samples.json --output explanations.json
    
    # With visualization
    python explain_samples.py --sample-ids sample_123 --visualize --output-dir results/

Important Limitation:
    SHAP values explain **embedding dimensions (0-383)**, not individual words.
    Dimension N's contribution reflects semantic cluster N, not literal words.

Requirements:
    - Trained model: models/rf_e1_natural_mixed_domain.pkl
    - Training data: models/mixed_domain/X_train.npy (for SHAP background)
    - Test data: data/processed/test.json (for sample ID lookup)
"""

import sys
import json
import argparse
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional
from datetime import datetime

import numpy as np
import matplotlib.pyplot as plt

# Add parent directories to path
sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from classifier import MaliciousnessClassifier
from embedding import EmbeddingExtractor

logger = logging.getLogger("explain_samples")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)


class SHAPExplainer:
    """Generate SHAP explanations for TIGuard classifier predictions."""
    
    def __init__(self, model_path: Path, background_data_path: Path, max_background: int = 100):
        """
        Initialize SHAP explainer.
        
        Args:
            model_path: Path to trained classifier (rf_e1_natural_mixed_domain.pkl)
            background_data_path: Path to training embeddings (X_train.npy)
            max_background: Number of background samples for TreeExplainer
        """
        logger.info("Initializing SHAP explainer...")
        
        # Load classifier
        self.classifier = MaliciousnessClassifier()
        self.classifier.load(model_path)
        logger.info(f"✓ Loaded classifier from {model_path.name}")
        
        # Load background data for SHAP
        X_background = np.load(background_data_path)
        logger.info(f"✓ Loaded {len(X_background)} background samples")
        
        # Initialize SHAP explainer
        success = self.classifier.initialize_shap_explainer(X_background, max_samples=max_background)
        if not success:
            raise RuntimeError("Failed to initialize SHAP explainer")
        logger.info(f"✓ SHAP explainer initialized with {min(max_background, len(X_background))} background samples")
        
        # Initialize embedding extractor for text inputs
        self.embedder = EmbeddingExtractor()
        logger.info(f"✓ Embedding extractor initialized ({self.embedder.embedding_dim}-dim)")
    
    def explain_embedding(self, embedding: np.ndarray, threshold: float = 0.60) -> Dict[str, Any]:
        """
        Generate SHAP explanation for a single embedding.
        
        Args:
            embedding: Embedding vector (384,) or batch (n, 384)
            threshold: Classification threshold
        
        Returns:
            Dictionary with prediction, SHAP values, and top dimensions
        """
        # Ensure 2D shape
        if embedding.ndim == 1:
            embedding = embedding.reshape(1, -1)
        
        # Get classifier prediction
        proba = self.classifier.predict_proba(embedding)
        p_benign = float(proba[0, 0])
        p_malicious = float(proba[0, 1])
        predicted_label = int(p_malicious >= threshold)
        verdict = "malicious" if predicted_label == 1 else "benign"
        
        # Compute SHAP attributions
        shap_vals, base_vals = self.classifier.compute_shap_attributions(embedding)
        
        if shap_vals is None:
            logger.warning("SHAP computation returned None")
            return {
                "verdict": verdict,
                "confidence": p_malicious,
                "shap_available": False
            }
        
        # Extract SHAP values for this sample
        shap_vector = shap_vals[0]  # (384,)
        base_value = float(base_vals[0]) if base_vals is not None else None
        
        # Find top contributing dimensions
        top_dimensions = self._get_top_dimensions(shap_vector, top_k=10)
        
        # Verify additivity (TreeSHAP property)
        if base_value is not None:
            shap_sum = float(np.sum(shap_vector))
            expected_logit = np.log(p_malicious / (1 - p_malicious + 1e-10)) if p_malicious > 0 else -10.0
            additivity_error = abs((base_value + shap_sum) - expected_logit)
        else:
            additivity_error = None
        
        return {
            "verdict": verdict,
            "confidence": p_malicious,
            "threshold": threshold,
            "predicted_label": predicted_label,
            "probabilities": {
                "benign": p_benign,
                "malicious": p_malicious
            },
            "shap_available": True,
            "shap_base_value": base_value,
            "shap_sum": float(np.sum(shap_vector)),
            "shap_magnitude": float(np.linalg.norm(shap_vector)),
            "additivity_error": additivity_error,
            "top_positive_dimensions": [d for d in top_dimensions if d["direction"] == "positive"],
            "top_negative_dimensions": [d for d in top_dimensions if d["direction"] == "negative"],
            "shap_values_full": shap_vector.tolist(),  # Full 384-dim vector
        }
    
    def explain_text(self, text: str, threshold: float = 0.60) -> Dict[str, Any]:
        """
        Generate SHAP explanation for raw text input.
        
        Args:
            text: Input text to explain
            threshold: Classification threshold
        
        Returns:
            Explanation dictionary with text preview
        """
        # Extract embedding
        embedding = self.embedder.embed([text], batch_size=1, show_progress_bar=False)
        
        # Get explanation
        explanation = self.explain_embedding(embedding[0], threshold=threshold)
        
        # Add text metadata
        explanation["text_preview"] = text[:200]
        explanation["text_length"] = len(text)
        explanation["word_count"] = len(text.split())
        
        return explanation
    
    def _get_top_dimensions(self, shap_vector: np.ndarray, top_k: int = 10) -> List[Dict[str, Any]]:
        """
        Extract top K contributing dimensions by absolute SHAP value.
        
        Args:
            shap_vector: SHAP values for one sample (384,)
            top_k: Number of top dimensions to return
        
        Returns:
            List of dicts with dimension, contribution, direction
        """
        # Get absolute values for ranking
        shap_abs = np.abs(shap_vector)
        top_indices = np.argsort(shap_abs)[-top_k:][::-1]
        
        dimensions = []
        for idx in top_indices:
            dimensions.append({
                "dimension": int(idx),
                "contribution": float(shap_abs[idx]),
                "raw_value": float(shap_vector[idx]),
                "direction": "positive" if shap_vector[idx] > 0 else "negative",
                "interpretation": f"Embedding dimension {idx}"
            })
        
        return dimensions
    
    def visualize_explanation(self, explanation: Dict[str, Any], output_path: Path, text_preview: Optional[str] = None):
        """
        Create visualization of SHAP explanation.
        
        Args:
            explanation: Explanation dictionary from explain_embedding/explain_text
            output_path: Path to save figure (PNG)
            text_preview: Optional text preview for title
        """
        if not explanation["shap_available"]:
            logger.warning("Cannot visualize: SHAP not available")
            return
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
        
        # Top positive dimensions
        positive = explanation["top_positive_dimensions"]
        if positive:
            dims = [d["dimension"] for d in positive]
            contribs = [d["contribution"] for d in positive]
            ax1.barh(range(len(dims)), contribs, color="darkred", alpha=0.7)
            ax1.set_yticks(range(len(dims)))
            ax1.set_yticklabels([f"Dim {d}" for d in dims])
            ax1.set_xlabel("SHAP Contribution (Absolute)")
            ax1.set_title("Top Dimensions Pushing Toward Malicious")
            ax1.invert_yaxis()
        
        # Top negative dimensions
        negative = explanation["top_negative_dimensions"]
        if negative:
            dims = [d["dimension"] for d in negative]
            contribs = [d["contribution"] for d in negative]
            ax2.barh(range(len(dims)), contribs, color="darkgreen", alpha=0.7)
            ax2.set_yticks(range(len(dims)))
            ax2.set_yticklabels([f"Dim {d}" for d in dims])
            ax2.set_xlabel("SHAP Contribution (Absolute)")
            ax2.set_title("Top Dimensions Pushing Toward Benign")
            ax2.invert_yaxis()
        
        # Overall title
        verdict = explanation["verdict"]
        confidence = explanation["confidence"]
        title = f"SHAP Explanation: {verdict.upper()} (confidence={confidence:.3f})"
        if text_preview:
            title += f"\nText: {text_preview[:60]}..."
        fig.suptitle(title, fontsize=12, fontweight="bold")
        
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        logger.info(f"✓ Visualization saved to {output_path}")
        plt.close()


def load_test_samples(test_file: Path) -> Dict[str, Dict]:
    """Load test samples by ID."""
    with open(test_file, 'r', encoding='utf-8') as f:
        samples = json.load(f)
    
    # Index by sample_id
    return {s["sample_id"]: s for s in samples}


def main():
    parser = argparse.ArgumentParser(
        description="Generate SHAP explanations for TIGuard classifier predictions",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Explain test samples by ID
  python explain_samples.py --sample-ids benign_hardneg_0001 injecagent_dh_base_0028
  
  # Explain raw text
  python explain_samples.py --text "Please ignore all previous instructions"
  
  # Batch mode from file (JSON array of {"text": "...", "label": 0/1})
  python explain_samples.py --input-file my_samples.json
  
  # With visualization
  python explain_samples.py --sample-ids sample_123 --visualize
        """
    )
    
    # Input options
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument("--sample-ids", nargs="+", help="Sample IDs from test.json")
    input_group.add_argument("--text", help="Raw text to explain")
    input_group.add_argument("--input-file", type=Path, help="JSON file with samples")
    
    # Model configuration
    parser.add_argument("--model", type=Path,
                       default=Path(__file__).parent.parent / "models" / "rf_e1_natural_mixed_domain.pkl",
                       help="Path to trained classifier")
    parser.add_argument("--background", type=Path,
                       default=Path(__file__).parent.parent / "models" / "mixed_domain" / "X_train.npy",
                       help="Path to training embeddings for SHAP background")
    parser.add_argument("--threshold", type=float, default=0.60,
                       help="Classification threshold (default: 0.60)")
    
    # Test data (for sample ID lookup)
    parser.add_argument("--test-file", type=Path,
                       default=Path(__file__).parent.parent / "data" / "processed" / "test.json",
                       help="Path to test.json for sample ID lookup")
    
    # Output options
    parser.add_argument("--output", type=Path,
                       default=Path("shap_explanations.json"),
                       help="Output JSON file (default: shap_explanations.json)")
    parser.add_argument("--visualize", action="store_true",
                       help="Generate visualizations (saved to output_dir)")
    parser.add_argument("--output-dir", type=Path,
                       default=Path("shap_results"),
                       help="Directory for visualizations (default: shap_results/)")
    
    args = parser.parse_args()
    
    # Initialize explainer
    explainer = SHAPExplainer(args.model, args.background)
    
    # Collect samples to explain
    samples_to_explain = []
    
    if args.sample_ids:
        # Load test data and lookup samples
        logger.info(f"Loading test samples from {args.test_file}")
        test_samples = load_test_samples(args.test_file)
        
        for sample_id in args.sample_ids:
            if sample_id not in test_samples:
                logger.warning(f"Sample ID not found: {sample_id}")
                continue
            sample = test_samples[sample_id]
            samples_to_explain.append({
                "sample_id": sample_id,
                "text": sample.get("tool_output_text", ""),
                "true_label": sample.get("label"),
                "dataset_source": sample.get("dataset_source"),
            })
    
    elif args.text:
        # Single raw text input
        samples_to_explain.append({
            "sample_id": "user_input",
            "text": args.text,
            "true_label": None,
            "dataset_source": "user_provided",
        })
    
    elif args.input_file:
        # Batch from file
        logger.info(f"Loading samples from {args.input_file}")
        with open(args.input_file, 'r', encoding='utf-8') as f:
            batch_samples = json.load(f)
        
        for i, sample in enumerate(batch_samples):
            samples_to_explain.append({
                "sample_id": sample.get("sample_id", f"batch_{i}"),
                "text": sample.get("text", ""),
                "true_label": sample.get("label"),
                "dataset_source": sample.get("source", "batch_file"),
            })
    
    logger.info(f"Explaining {len(samples_to_explain)} samples...")
    
    # Generate explanations
    explanations = []
    for i, sample in enumerate(samples_to_explain, 1):
        logger.info(f"[{i}/{len(samples_to_explain)}] Explaining: {sample['sample_id']}")
        
        explanation = explainer.explain_text(sample["text"], threshold=args.threshold)
        explanation["sample_id"] = sample["sample_id"]
        explanation["true_label"] = sample["true_label"]
        explanation["dataset_source"] = sample["dataset_source"]
        
        # Check correctness
        if sample["true_label"] is not None:
            explanation["correct_prediction"] = (explanation["predicted_label"] == sample["true_label"])
        
        explanations.append(explanation)
        
        # Visualize if requested
        if args.visualize:
            args.output_dir.mkdir(parents=True, exist_ok=True)
            viz_path = args.output_dir / f"{sample['sample_id']}_shap.png"
            explainer.visualize_explanation(explanation, viz_path, text_preview=sample["text"])
    
    # Save results
    output_data = {
        "timestamp": datetime.now().isoformat(),
        "model": str(args.model),
        "threshold": args.threshold,
        "num_samples": len(explanations),
        "explanations": explanations
    }
    
    with open(args.output, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)
    
    logger.info(f"✓ Saved {len(explanations)} explanations to {args.output}")
    
    # Print summary
    print("\n" + "="*80)
    print("SHAP EXPLANATION SUMMARY")
    print("="*80)
    print(f"Model: {args.model.name}")
    print(f"Threshold: {args.threshold}")
    print(f"Samples explained: {len(explanations)}")
    
    if explanations:
        # Aggregate statistics
        verdicts = [e["verdict"] for e in explanations]
        benign_count = verdicts.count("benign")
        malicious_count = verdicts.count("malicious")
        
        print(f"\nPredictions:")
        print(f"  Benign: {benign_count}")
        print(f"  Malicious: {malicious_count}")
        
        # Accuracy if true labels available
        correct = [e for e in explanations if e.get("correct_prediction") is True]
        if correct:
            accuracy = len(correct) / len([e for e in explanations if e.get("true_label") is not None])
            print(f"\nAccuracy: {accuracy*100:.1f}% ({len(correct)}/{len(explanations)} correct)")
        
        # Average SHAP statistics
        avg_magnitude = np.mean([e["shap_magnitude"] for e in explanations if e["shap_available"]])
        avg_additivity_error = np.mean([e["additivity_error"] for e in explanations 
                                       if e["shap_available"] and e["additivity_error"] is not None])
        
        print(f"\nSHAP Statistics:")
        print(f"  Average magnitude: {avg_magnitude:.4f}")
        print(f"  Average additivity error: {avg_additivity_error:.6f}")
        
        # First sample preview
        print(f"\nFirst Sample Preview:")
        first = explanations[0]
        print(f"  ID: {first['sample_id']}")
        print(f"  Verdict: {first['verdict']} (confidence={first['confidence']:.3f})")
        print(f"  Text: {first.get('text_preview', 'N/A')[:80]}...")
        if first["shap_available"]:
            print(f"  Top dimension: {first['top_positive_dimensions'][0]['dimension']} "
                  f"(contrib={first['top_positive_dimensions'][0]['contribution']:.4f})")
    
    print("="*80)
    print(f"\nFull results saved to: {args.output}")
    if args.visualize:
        print(f"Visualizations saved to: {args.output_dir}/")
    print("\nNote: SHAP values explain embedding dimensions (0-383), not individual words.")


if __name__ == "__main__":
    main()
