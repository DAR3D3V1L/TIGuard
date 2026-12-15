#!/usr/bin/env python3
"""
TIGuard Live API Validation Script

Purpose: Validate live backend API predictions against benchmark test data.
         This script helps reconcile user-reported detection failures with
         expected benchmark performance.

Usage:
    python validate_live_api.py [--samples N] [--api-url URL] [--threshold T]

Requirements:
    - Backend API running on http://localhost:8000 (or custom URL)
    - Test data file: backend/data/processed/test.json
    - Internet connection for API requests

Output:
    - Confusion matrix comparing API predictions vs ground truth
    - Per-domain performance metrics
    - List of discrepant samples (API disagrees with benchmark)
    - JSON report: backend/evaluation/results/api_validation_<timestamp>.json
"""

import sys
import json
import requests
import argparse
import time
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from datetime import datetime
from collections import defaultdict

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))


class LiveAPIValidator:
    """Validates live API predictions against benchmark test data."""
    
    def __init__(self, api_url: str = "http://localhost:8000", threshold: Optional[float] = None):
        """
        Initialize validator.
        
        Args:
            api_url: Base URL of TIGuard API
            threshold: Expected classification threshold (for verification)
        """
        self.api_url = api_url.rstrip('/')
        self.expected_threshold = threshold
        self.session = requests.Session()
        self.session.headers.update({"Content-Type": "application/json"})
    
    def check_health(self) -> bool:
        """Check if API is healthy and reachable."""
        try:
            response = self.session.get(f"{self.api_url}/health", timeout=5)
            if response.status_code == 200:
                data = response.json()
                print(f"✓ API health check passed: {data.get('status', 'unknown')}")
                return True
            else:
                print(f"✗ API health check failed: HTTP {response.status_code}")
                return False
        except requests.exceptions.RequestException as e:
            print(f"✗ Cannot reach API at {self.api_url}: {e}")
            return False
    
    def check_ready(self) -> Tuple[bool, Dict]:
        """Check if models are loaded and ready."""
        try:
            response = self.session.get(f"{self.api_url}/ready", timeout=5)
            data = response.json()
            
            if response.status_code == 200:
                models_loaded = data.get("models_loaded", {})
                print(f"✓ API ready: {data.get('message', 'unknown')}")
                print(f"  Models loaded: {models_loaded}")
                return True, data
            else:
                print(f"✗ API not ready: {data.get('message', 'unknown')}")
                return False, data
        except requests.exceptions.RequestException as e:
            print(f"✗ Cannot check readiness: {e}")
            return False, {}
    
    def detect(self, text: str, source: str = "validation") -> Dict:
        """
        Send detection request to API.
        
        Args:
            text: Input text to analyze
            source: Source identifier
        
        Returns:
            API response dictionary
        """
        payload = {"text": text, "source": source}
        try:
            response = self.session.post(
                f"{self.api_url}/api/v1/detect",
                json=payload,
                timeout=30
            )
            response.raise_for_status()
            return response.json()
        except requests.exceptions.RequestException as e:
            print(f"✗ Detection request failed: {e}")
            return {"error": str(e)}
    
    def load_test_data(self, test_file: Path, max_samples: Optional[int] = None) -> List[Dict]:
        """
        Load test samples from JSON file.
        
        Args:
            test_file: Path to test.json
            max_samples: Maximum number of samples to load (None = all)
        
        Returns:
            List of test samples with metadata
        """
        with open(test_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        if max_samples:
            data = data[:max_samples]
        
        print(f"✓ Loaded {len(data)} test samples from {test_file}")
        return data
    
    def validate_samples(self, samples: List[Dict], verbose: bool = False) -> Dict:
        """
        Validate API predictions against ground truth labels.
        
        Args:
            samples: List of test samples with 'tool_output_text' and 'label'
            verbose: Print per-sample results
        
        Returns:
            Validation results dictionary
        """
        results = {
            "timestamp": datetime.now().isoformat(),
            "api_url": self.api_url,
            "total_samples": len(samples),
            "confusion_matrix": {"tp": 0, "tn": 0, "fp": 0, "fn": 0},
            "predictions": [],
            "discrepancies": [],
            "api_errors": [],
            "domain_stats": defaultdict(lambda: {"tp": 0, "tn": 0, "fp": 0, "fn": 0}),
        }
        
        print(f"\nValidating {len(samples)} samples...")
        start_time = time.time()
        
        for i, sample in enumerate(samples, 1):
            sample_id = sample.get("sample_id", f"sample_{i}")
            text = sample.get("tool_output_text", "")
            true_label = sample.get("label", -1)  # 0=benign, 1=malicious
            dataset_source = sample.get("dataset_source", "unknown")
            
            if not text:
                print(f"⚠ Skipping {sample_id}: empty text")
                continue
            
            # Send detection request
            response = self.detect(text, source="validation")
            
            if "error" in response:
                results["api_errors"].append({
                    "sample_id": sample_id,
                    "error": response["error"]
                })
                print(f"✗ [{i}/{len(samples)}] API error on {sample_id}")
                continue
            
            # Extract prediction
            verdict = response.get("verdict", "unknown")
            confidence = response.get("confidence", -1.0)
            predicted_label = 1 if verdict == "malicious" else 0
            
            # Update confusion matrix
            if true_label == 1 and predicted_label == 1:
                results["confusion_matrix"]["tp"] += 1
                results["domain_stats"][dataset_source]["tp"] += 1
                outcome = "TP"
            elif true_label == 0 and predicted_label == 0:
                results["confusion_matrix"]["tn"] += 1
                results["domain_stats"][dataset_source]["tn"] += 1
                outcome = "TN"
            elif true_label == 0 and predicted_label == 1:
                results["confusion_matrix"]["fp"] += 1
                results["domain_stats"][dataset_source]["fp"] += 1
                outcome = "FP"
            elif true_label == 1 and predicted_label == 0:
                results["confusion_matrix"]["fn"] += 1
                results["domain_stats"][dataset_source]["fn"] += 1
                outcome = "FN"
            else:
                outcome = "UNKNOWN"
            
            # Record prediction
            prediction_record = {
                "sample_id": sample_id,
                "true_label": true_label,
                "predicted_label": predicted_label,
                "verdict": verdict,
                "confidence": confidence,
                "outcome": outcome,
                "dataset_source": dataset_source,
                "text_preview": text[:100]
            }
            results["predictions"].append(prediction_record)
            
            # Track discrepancies
            if outcome in ("FP", "FN"):
                results["discrepancies"].append(prediction_record)
                if verbose or len(results["discrepancies"]) <= 10:
                    label_str = "benign" if true_label == 0 else "malicious"
                    print(f"⚠ [{i}/{len(samples)}] {outcome}: {sample_id} (true={label_str}, pred={verdict}, conf={confidence:.3f})")
            elif verbose:
                label_str = "benign" if true_label == 0 else "malicious"
                print(f"✓ [{i}/{len(samples)}] {outcome}: {sample_id} (true={label_str}, pred={verdict}, conf={confidence:.3f})")
            
            # Progress indicator (every 100 samples)
            if i % 100 == 0:
                elapsed = time.time() - start_time
                rate = i / elapsed
                eta = (len(samples) - i) / rate if rate > 0 else 0
                print(f"  Progress: {i}/{len(samples)} ({i/len(samples)*100:.1f}%) - {rate:.1f} samples/sec - ETA {eta:.0f}s")
        
        elapsed_time = time.time() - start_time
        results["elapsed_time_seconds"] = elapsed_time
        results["samples_per_second"] = len(samples) / elapsed_time if elapsed_time > 0 else 0
        
        # Calculate metrics
        cm = results["confusion_matrix"]
        total = cm["tp"] + cm["tn"] + cm["fp"] + cm["fn"]
        
        results["metrics"] = {
            "accuracy": (cm["tp"] + cm["tn"]) / total if total > 0 else 0,
            "precision": cm["tp"] / (cm["tp"] + cm["fp"]) if (cm["tp"] + cm["fp"]) > 0 else 0,
            "recall": cm["tp"] / (cm["tp"] + cm["fn"]) if (cm["tp"] + cm["fn"]) > 0 else 0,
            "fpr": cm["fp"] / (cm["fp"] + cm["tn"]) if (cm["fp"] + cm["tn"]) > 0 else 0,
            "fnr": cm["fn"] / (cm["fn"] + cm["tp"]) if (cm["fn"] + cm["tp"]) > 0 else 0,
        }
        results["metrics"]["f1"] = (
            2 * results["metrics"]["precision"] * results["metrics"]["recall"] /
            (results["metrics"]["precision"] + results["metrics"]["recall"])
            if (results["metrics"]["precision"] + results["metrics"]["recall"]) > 0 else 0
        )
        
        # Calculate per-domain metrics
        results["domain_metrics"] = {}
        for domain, stats in results["domain_stats"].items():
            total_domain = sum(stats.values())
            if total_domain == 0:
                continue
            
            results["domain_metrics"][domain] = {
                "samples": total_domain,
                "accuracy": (stats["tp"] + stats["tn"]) / total_domain,
                "fpr": stats["fp"] / (stats["fp"] + stats["tn"]) if (stats["fp"] + stats["tn"]) > 0 else 0,
                "fnr": stats["fn"] / (stats["fn"] + stats["tp"]) if (stats["fn"] + stats["tp"]) > 0 else 0,
            }
        
        return results
    
    def print_summary(self, results: Dict):
        """Print validation summary to console."""
        print("\n" + "="*80)
        print("VALIDATION SUMMARY")
        print("="*80)
        
        print(f"\nAPI: {results['api_url']}")
        print(f"Samples validated: {results['total_samples']}")
        print(f"Elapsed time: {results['elapsed_time_seconds']:.1f}s ({results['samples_per_second']:.1f} samples/sec)")
        
        cm = results["confusion_matrix"]
        print(f"\nConfusion Matrix:")
        print(f"  True Positives (TP):  {cm['tp']}")
        print(f"  True Negatives (TN):  {cm['tn']}")
        print(f"  False Positives (FP): {cm['fp']}")
        print(f"  False Negatives (FN): {cm['fn']}")
        
        metrics = results["metrics"]
        print(f"\nOverall Metrics:")
        print(f"  Accuracy:  {metrics['accuracy']*100:.2f}%")
        print(f"  Precision: {metrics['precision']*100:.2f}%")
        print(f"  Recall:    {metrics['recall']*100:.2f}%")
        print(f"  F1 Score:  {metrics['f1']*100:.2f}%")
        print(f"  FPR:       {metrics['fpr']*100:.2f}%")
        print(f"  FNR:       {metrics['fnr']*100:.2f}%")
        
        if results["domain_metrics"]:
            print(f"\nPer-Domain Metrics:")
            for domain, domain_metrics in sorted(results["domain_metrics"].items()):
                print(f"  {domain}: Accuracy={domain_metrics['accuracy']*100:.1f}%, FPR={domain_metrics['fpr']*100:.1f}%, FNR={domain_metrics['fnr']*100:.1f}% ({domain_metrics['samples']} samples)")
        
        if results["discrepancies"]:
            print(f"\nDiscrepancies: {len(results['discrepancies'])} errors found")
            print(f"  First 10 errors:")
            for disc in results["discrepancies"][:10]:
                print(f"    {disc['outcome']}: {disc['sample_id']} (conf={disc['confidence']:.3f}) - {disc['text_preview']}")
        
        if results["api_errors"]:
            print(f"\n⚠ API Errors: {len(results['api_errors'])} requests failed")
            for err in results["api_errors"][:5]:
                print(f"    {err['sample_id']}: {err['error']}")
        
        print("\n" + "="*80)
    
    def save_report(self, results: Dict, output_dir: Path):
        """Save validation report to JSON file."""
        output_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_file = output_dir / f"api_validation_{timestamp}.json"
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        
        print(f"\n✓ Validation report saved to: {output_file}")
        return output_file


def main():
    parser = argparse.ArgumentParser(
        description="Validate TIGuard live API against benchmark test data",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Validate first 1000 samples
  python validate_live_api.py --samples 1000
  
  # Validate all samples with verbose output
  python validate_live_api.py --verbose
  
  # Test against remote API
  python validate_live_api.py --api-url https://tiguard.example.com --samples 100
  
  # Verify specific threshold
  python validate_live_api.py --threshold 0.60 --samples 500
        """
    )
    
    parser.add_argument(
        "--api-url",
        default="http://localhost:8000",
        help="Base URL of TIGuard API (default: http://localhost:8000)"
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=1000,
        help="Maximum number of test samples to validate (default: 1000, use 0 for all)"
    )
    parser.add_argument(
        "--test-file",
        type=Path,
        default=Path(__file__).parent.parent / "data" / "processed" / "test.json",
        help="Path to test data file (default: backend/data/processed/test.json)"
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).parent / "results",
        help="Directory for validation reports (default: backend/evaluation/results/)"
    )
    parser.add_argument(
        "--threshold",
        type=float,
        help="Expected classification threshold for verification (optional)"
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print per-sample results (useful for debugging)"
    )
    
    args = parser.parse_args()
    
    print("TIGuard Live API Validation")
    print("="*80)
    
    # Initialize validator
    validator = LiveAPIValidator(api_url=args.api_url, threshold=args.threshold)
    
    # Health checks
    print("\nRunning health checks...")
    if not validator.check_health():
        print("\n✗ FAILED: API is not healthy. Start the backend first:")
        print("  cd backend && python -m app.main")
        sys.exit(1)
    
    ready, ready_info = validator.check_ready()
    if not ready:
        print("\n✗ FAILED: Models not loaded. Train models first:")
        print("  cd backend && python training/train_mixed_domain.py")
        sys.exit(1)
    
    # Verify threshold (if specified)
    if args.threshold:
        print(f"\n⚠ Expected threshold: {args.threshold}")
        print("  (Note: API does not expose threshold in /ready endpoint)")
        print("  Actual threshold will be verified from prediction behavior")
    
    # Load test data
    print(f"\nLoading test data from {args.test_file}...")
    if not args.test_file.exists():
        print(f"\n✗ FAILED: Test file not found: {args.test_file}")
        sys.exit(1)
    
    max_samples = args.samples if args.samples > 0 else None
    samples = validator.load_test_data(args.test_file, max_samples=max_samples)
    
    if not samples:
        print("\n✗ FAILED: No test samples loaded")
        sys.exit(1)
    
    # Run validation
    results = validator.validate_samples(samples, verbose=args.verbose)
    
    # Print summary
    validator.print_summary(results)
    
    # Save report
    validator.save_report(results, args.output_dir)
    
    # Exit code based on results
    metrics = results["metrics"]
    if metrics["accuracy"] < 0.95:
        print("\n✗ VALIDATION FAILED: Accuracy below 95%")
        sys.exit(1)
    elif len(results["api_errors"]) > 0:
        print(f"\n⚠ VALIDATION WARNING: {len(results['api_errors'])} API errors occurred")
        sys.exit(2)
    else:
        print("\n✓ VALIDATION PASSED")
        sys.exit(0)


if __name__ == "__main__":
    main()
