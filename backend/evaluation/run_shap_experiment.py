#!/usr/bin/env python3
"""
Comprehensive SHAP Experiment - Research Objective 3

Purpose:
    Analyze SHAP explanations across different prediction categories and domains
    to understand what the classifier learned and why it makes errors.

Experiment Design:
    - Use ALL false positives (6 samples)
    - Use ALL false negatives (9 samples)
    - Sample 20 true positives (stratified by domain)
    - Sample 20 true negatives (stratified by domain)
    - Total: ~55 samples for detailed analysis

Analysis:
    - Per-sample SHAP explanations
    - Dimension importance aggregation
    - TP/TN/FP/FN pattern comparison
    - Tool vs email domain comparison
    - Computation time benchmarking
"""

import sys
import json
import time
import argparse
from pathlib import Path
from typing import List, Dict, Any
from datetime import datetime
from collections import defaultdict, Counter

import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from classifier import MaliciousnessClassifier
from embedding import EmbeddingExtractor

# Set plotting style
plt.style.use('default')
plt.rcParams['figure.dpi'] = 150
plt.rcParams['axes.grid'] = True


class SHAPExperiment:
    """Comprehensive SHAP experiment for Research Objective 3."""
    
    def __init__(self, model_path: Path, background_path: Path, threshold: float = 0.60):
        """Initialize experiment."""
        print("="*80)
        print("SHAP EXPERIMENT - RESEARCH OBJECTIVE 3")
        print("="*80)
        print(f"\nInitializing...")
        
        # Load classifier
        self.classifier = MaliciousnessClassifier()
        self.classifier.load(model_path)
        print(f"[OK] Loaded classifier: {model_path.name}")
        
        # Initialize SHAP explainer
        X_background = np.load(background_path)
        self.classifier.initialize_shap_explainer(X_background, max_samples=100)
        print(f"[OK] SHAP explainer initialized")
        
        # Initialize embedder
        self.embedder = EmbeddingExtractor()
        print(f"[OK] Embedding extractor initialized ({self.embedder.embedding_dim}-dim)")
        
        self.threshold = threshold
        self.results = {
            "timestamp": datetime.now().isoformat(),
            "model": str(model_path),
            "threshold": threshold,
            "samples": []
        }
    
    def explain_sample(self, text: str, sample_id: str, true_label: int, 
                      dataset_source: str) -> Dict[str, Any]:
        """Generate SHAP explanation for one sample with timing."""
        # Embedding (timed separately)
        t0 = time.perf_counter()
        embedding = self.embedder.embed([text], batch_size=1, show_progress_bar=False)
        embedding_time = time.perf_counter() - t0
        
        # Classifier prediction
        t0 = time.perf_counter()
        proba = self.classifier.predict_proba(embedding)
        p_malicious = float(proba[0, 1])
        pred_label = int(p_malicious >= self.threshold)
        prediction_time = time.perf_counter() - t0
        
        # SHAP computation
        t0 = time.perf_counter()
        shap_vals, base_vals = self.classifier.compute_shap_attributions(embedding)
        shap_time = time.perf_counter() - t0
        
        if shap_vals is None:
            return None
        
        shap_vector = shap_vals[0]
        base_value = float(base_vals[0]) if base_vals is not None else None
        
        # Analysis
        shap_sum = float(np.sum(shap_vector))
        shap_magnitude = float(np.linalg.norm(shap_vector))
        
        # Top dimensions
        shap_abs = np.abs(shap_vector)
        top_indices = np.argsort(shap_abs)[-20:][::-1]  # Top 20
        
        top_dimensions = []
        for idx in top_indices:
            top_dimensions.append({
                "dimension": int(idx),
                "contribution": float(shap_abs[idx]),
                "raw_value": float(shap_vector[idx]),
                "direction": "positive" if shap_vector[idx] > 0 else "negative"
            })
        
        # Categorize
        outcome = self._categorize(true_label, pred_label)
        
        return {
            "sample_id": sample_id,
            "true_label": true_label,
            "predicted_label": pred_label,
            "p_malicious": p_malicious,
            "outcome": outcome,
            "dataset_source": dataset_source,
            "correct": (true_label == pred_label),
            "text_length": len(text),
            "word_count": len(text.split()),
            "shap_base_value": base_value,
            "shap_sum": shap_sum,
            "shap_magnitude": shap_magnitude,
            "additivity_check": abs((base_value + shap_sum) - p_malicious) if base_value else None,
            "top_dimensions": top_dimensions,
            "timing": {
                "embedding_ms": embedding_time * 1000,
                "prediction_ms": prediction_time * 1000,
                "shap_ms": shap_time * 1000,
                "total_ms": (embedding_time + prediction_time + shap_time) * 1000
            }
        }
    
    def _categorize(self, true_label: int, pred_label: int) -> str:
        """Categorize prediction outcome."""
        if true_label == 1 and pred_label == 1:
            return "TP"
        elif true_label == 0 and pred_label == 0:
            return "TN"
        elif true_label == 0 and pred_label == 1:
            return "FP"
        elif true_label == 1 and pred_label == 0:
            return "FN"
        else:
            return "UNKNOWN"
    
    def run_experiment(self, test_file: Path, validation_file: Path):
        """Run comprehensive SHAP experiment."""
        print(f"\nLoading test data from {test_file}")
        with open(test_file, 'r', encoding='utf-8') as f:
            test_samples = {s["sample_id"]: s for s in json.load(f)}
        
        print(f"Loading validation results from {validation_file}")
        with open(validation_file, 'r', encoding='utf-8') as f:
            val_results = json.load(f)
        
        # Categorize samples
        categorized = defaultdict(list)
        for pred in val_results['predictions']:
            sample_id = pred['sample_id']
            outcome = pred['outcome']
            source = pred.get('dataset_source', test_samples.get(sample_id, {}).get('dataset_source', 'unknown'))
            categorized[outcome].append((sample_id, source))
        
        print(f"\nSample counts:")
        print(f"  TP: {len(categorized['TP'])}")
        print(f"  TN: {len(categorized['TN'])}")
        print(f"  FP: {len(categorized['FP'])}")
        print(f"  FN: {len(categorized['FN'])}")
        
        # Select samples for analysis
        selected_samples = []
        
        # ALL false positives and false negatives (critical for understanding errors)
        print(f"\nSelecting ALL {len(categorized['FP'])} false positives...")
        for sample_id, source in categorized['FP']:
            selected_samples.append((sample_id, source))
        
        print(f"Selecting ALL {len(categorized['FN'])} false negatives...")
        for sample_id, source in categorized['FN']:
            selected_samples.append((sample_id, source))
        
        # Stratified sample of correct predictions
        np.random.seed(42)  # Reproducible sampling
        
        # TP: 10 tool, 10 email (if available)
        tp_tool = [(sid, src) for sid, src in categorized['TP'] if 'injecagent' in src.lower() or 'tool' in src.lower()]
        tp_email = [(sid, src) for sid, src in categorized['TP'] if 'email' in src.lower() or 'llmail' in src.lower()]
        
        selected_tp_tool = list(np.random.choice(len(tp_tool), min(10, len(tp_tool)), replace=False))
        selected_tp_email = list(np.random.choice(len(tp_email), min(10, len(tp_email)), replace=False))
        
        for idx in selected_tp_tool:
            selected_samples.append(tp_tool[idx])
        for idx in selected_tp_email:
            selected_samples.append(tp_email[idx])
        
        print(f"Selected {len(selected_tp_tool)} TP tool, {len(selected_tp_email)} TP email")
        
        # TN: 10 tool, 10 generated benign
        tn_tool = [(sid, src) for sid, src in categorized['TN'] if 'injecagent' in src.lower() or 'tool' in src.lower()]
        tn_generated = [(sid, src) for sid, src in categorized['TN'] if 'generated' in src.lower()]
        
        selected_tn_tool = list(np.random.choice(len(tn_tool), min(10, len(tn_tool)), replace=False))
        selected_tn_gen = list(np.random.choice(len(tn_generated), min(10, len(tn_generated)), replace=False))
        
        for idx in selected_tn_tool:
            selected_samples.append(tn_tool[idx])
        for idx in selected_tn_gen:
            selected_samples.append(tn_generated[idx])
        
        print(f"Selected {len(selected_tn_tool)} TN tool, {len(selected_tn_gen)} TN generated")
        
        print(f"\nTotal samples for detailed analysis: {len(selected_samples)}")
        
        # Generate explanations
        print(f"\nGenerating SHAP explanations...")
        for i, (sample_id, source) in enumerate(selected_samples, 1):
            if sample_id not in test_samples:
                print(f"  [{i}/{len(selected_samples)}] SKIP: {sample_id} not found")
                continue
            
            sample = test_samples[sample_id]
            text = sample.get("tool_output_text", "")
            true_label = sample.get("label")
            
            print(f"  [{i}/{len(selected_samples)}] Explaining: {sample_id}")
            
            explanation = self.explain_sample(text, sample_id, true_label, source)
            if explanation:
                self.results["samples"].append(explanation)
        
        print(f"\n[OK] Generated {len(self.results['samples'])} explanations")
    
    def analyze_results(self):
        """Analyze and aggregate SHAP results."""
        print(f"\n{'='*80}")
        print("ANALYZING RESULTS")
        print("="*80)
        
        samples = self.results["samples"]
        
        # Aggregate by outcome
        by_outcome = defaultdict(list)
        for s in samples:
            by_outcome[s["outcome"]].append(s)
        
        # Aggregate by domain
        by_domain = defaultdict(list)
        for s in samples:
            if 'injecagent' in s["dataset_source"].lower() or 'tool' in s["dataset_source"].lower():
                by_domain['tool'].append(s)
            elif 'email' in s["dataset_source"].lower() or 'llmail' in s["dataset_source"].lower():
                by_domain['email'].append(s)
            else:
                by_domain['other'].append(s)
        
        # Statistics
        self.results["statistics"] = {
            "by_outcome": {},
            "by_domain": {},
            "timing": {},
            "dimension_importance": {},
            "cohens_d_analysis": {}
        }
        
        # By outcome
        for outcome, group in by_outcome.items():
            mags = [s["shap_magnitude"] for s in group]
            self.results["statistics"]["by_outcome"][outcome] = {
                "count": len(group),
                "mean_magnitude": float(np.mean(mags)),
                "std_magnitude": float(np.std(mags)),
                "median_magnitude": float(np.median(mags)),
                "mean_p_malicious": float(np.mean([s["p_malicious"] for s in group]))
            }
        
        # By domain
        for domain, group in by_domain.items():
            mags = [s["shap_magnitude"] for s in group]
            self.results["statistics"]["by_domain"][domain] = {
                "count": len(group),
                "mean_magnitude": float(np.mean(mags)),
                "std_magnitude": float(np.std(mags))
            }
        
        # Timing statistics
        all_times = [s["timing"]["shap_ms"] for s in samples]
        self.results["statistics"]["timing"] = {
            "shap_mean_ms": float(np.mean(all_times)),
            "shap_median_ms": float(np.median(all_times)),
            "shap_std_ms": float(np.std(all_times)),
            "shap_p95_ms": float(np.percentile(all_times, 95)),
            "shap_min_ms": float(np.min(all_times)),
            "shap_max_ms": float(np.max(all_times)),
            "num_samples": len(samples)
        }
        
        # Cohen's d analysis: Benign vs Malicious SHAP magnitude
        benign_samples = [s for s in samples if s["true_label"] == 0]
        malicious_samples = [s for s in samples if s["true_label"] == 1]
        
        if benign_samples and malicious_samples:
            benign_mags = np.array([s["shap_magnitude"] for s in benign_samples])
            malicious_mags = np.array([s["shap_magnitude"] for s in malicious_samples])
            
            # Cohen's d
            pooled_std = np.sqrt(
                ((len(benign_mags) - 1) * np.var(benign_mags, ddof=1) + 
                 (len(malicious_mags) - 1) * np.var(malicious_mags, ddof=1)) /
                (len(benign_mags) + len(malicious_mags) - 2)
            )
            cohens_d = (np.mean(benign_mags) - np.mean(malicious_mags)) / pooled_std
            
            # T-test
            t_stat, p_value = stats.ttest_ind(benign_mags, malicious_mags)
            
            self.results["statistics"]["cohens_d_analysis"] = {
                "metric": "SHAP magnitude (L2 norm)",
                "group_1": "benign (true_label=0)",
                "group_2": "malicious (true_label=1)",
                "benign_n": len(benign_mags),
                "benign_mean": float(np.mean(benign_mags)),
                "benign_std": float(np.std(benign_mags, ddof=1)),
                "malicious_n": len(malicious_mags),
                "malicious_mean": float(np.mean(malicious_mags)),
                "malicious_std": float(np.std(malicious_mags, ddof=1)),
                "cohens_d": float(cohens_d),
                "pooled_std": float(pooled_std),
                "t_statistic": float(t_stat),
                "p_value": float(p_value),
                "interpretation": self._interpret_cohens_d(cohens_d),
                "note": "Positive Cohen's d means benign samples have higher SHAP magnitude"
            }
        
        # Dimension importance aggregation
        dimension_contributions = defaultdict(lambda: {"total": 0.0, "count": 0, "positive": 0, "negative": 0})
        
        for s in samples:
            for dim in s["top_dimensions"][:10]:  # Top 10 per sample
                d_id = dim["dimension"]
                dimension_contributions[d_id]["total"] += dim["contribution"]
                dimension_contributions[d_id]["count"] += 1
                if dim["direction"] == "positive":
                    dimension_contributions[d_id]["positive"] += 1
                else:
                    dimension_contributions[d_id]["negative"] += 1
        
        # Sort by total contribution
        sorted_dims = sorted(dimension_contributions.items(), 
                           key=lambda x: x[1]["total"], reverse=True)[:20]
        
        self.results["statistics"]["dimension_importance"] = {
            f"dim_{d_id}": {
                "dimension": d_id,
                "total_contribution": float(stats["total"]),
                "appearance_count": stats["count"],
                "positive_count": stats["positive"],
                "negative_count": stats["negative"],
                "avg_contribution": float(stats["total"] / stats["count"])
            }
            for d_id, stats in sorted_dims
        }
        
        self._print_statistics()
    
    def _interpret_cohens_d(self, d: float) -> str:
        """Interpret Cohen's d effect size."""
        abs_d = abs(d)
        if abs_d < 0.2:
            return "negligible"
        elif abs_d < 0.5:
            return "small"
        elif abs_d < 0.8:
            return "medium"
        else:
            return "large"
    
    def _print_statistics(self):
        """Print analysis statistics."""
        stats = self.results["statistics"]
        
        print(f"\nBy Outcome:")
        for outcome in ["TP", "TN", "FP", "FN"]:
            if outcome in stats["by_outcome"]:
                s = stats["by_outcome"][outcome]
                print(f"  {outcome}: n={s['count']}, "
                      f"mean_mag={s['mean_magnitude']:.4f}, "
                      f"mean_p={s['mean_p_malicious']:.3f}")
        
        print(f"\nBy Domain:")
        for domain, s in stats["by_domain"].items():
            print(f"  {domain}: n={s['count']}, mean_mag={s['mean_magnitude']:.4f}")
        
        print(f"\nTiming (SHAP computation only):")
        t = stats["timing"]
        print(f"  Mean: {t['shap_mean_ms']:.1f}ms")
        print(f"  Median: {t['shap_median_ms']:.1f}ms")
        print(f"  P95: {t['shap_p95_ms']:.1f}ms")
        print(f"  Range: [{t['shap_min_ms']:.1f}, {t['shap_max_ms']:.1f}]ms")
        
        print(f"\nCohens d Analysis:")
        cd = stats["cohens_d_analysis"]
        if cd:
            print(f"  Metric: {cd['metric']}")
            print(f"  Groups: {cd['group_1']} (n={cd['benign_n']}) vs {cd['group_2']} (n={cd['malicious_n']})")
            print(f"  Benign: mean={cd['benign_mean']:.4f}, std={cd['benign_std']:.4f}")
            print(f"  Malicious: mean={cd['malicious_mean']:.4f}, std={cd['malicious_std']:.4f}")
            print(f"  Cohen's d: {cd['cohens_d']:.3f} ({cd['interpretation']})")
            print(f"  P-value: {cd['p_value']:.4f}")
            print(f"  Note: {cd['note']}")
        
        print(f"\nTop 10 Most Important Dimensions:")
        dim_imp = stats["dimension_importance"]
        for i, (key, dim) in enumerate(list(dim_imp.items())[:10], 1):
            print(f"  {i}. Dim {dim['dimension']}: "
                  f"total={dim['total_contribution']:.3f}, "
                  f"appearances={dim['appearance_count']}, "
                  f"pos/neg={dim['positive_count']}/{dim['negative_count']}")
    
    def create_visualizations(self, output_dir: Path):
        """Generate research visualizations."""
        output_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n{'='*80}")
        print("GENERATING VISUALIZATIONS")
        print("="*80)
        
        samples = self.results["samples"]
        stats = self.results["statistics"]
        
        # 1. SHAP magnitude by outcome
        self._plot_magnitude_by_outcome(samples, output_dir / "magnitude_by_outcome.png")
        
        # 2. SHAP magnitude by domain
        self._plot_magnitude_by_domain(samples, output_dir / "magnitude_by_domain.png")
        
        # 3. Dimension importance
        self._plot_dimension_importance(stats, output_dir / "dimension_importance.png")
        
        # 4. TP/TN vs FP/FN comparison
        self._plot_error_comparison(samples, output_dir / "error_comparison.png")
        
        # 5. Timing distribution
        self._plot_timing(samples, output_dir / "timing_distribution.png")
        
        print(f"\n[OK] Saved visualizations to {output_dir}/")
    
    def _plot_magnitude_by_outcome(self, samples, path):
        """Plot SHAP magnitude distributions by prediction outcome."""
        fig, ax = plt.subplots(figsize=(10, 6))
        
        outcomes = ["TP", "TN", "FP", "FN"]
        data = []
        labels = []
        
        for outcome in outcomes:
            outcome_samples = [s for s in samples if s["outcome"] == outcome]
            if outcome_samples:
                mags = [s["shap_magnitude"] for s in outcome_samples]
                data.append(mags)
                labels.append(f"{outcome} (n={len(outcome_samples)})")
        
        bp = ax.boxplot(data, tick_labels=labels, patch_artist=True)
        for patch, outcome in zip(bp['boxes'], outcomes):
            if outcome == "FP":
                patch.set_facecolor('salmon')
            elif outcome == "FN":
                patch.set_facecolor('lightcoral')
            elif outcome == "TP":
                patch.set_facecolor('lightgreen')
            else:
                patch.set_facecolor('lightblue')
        
        ax.set_ylabel("SHAP Magnitude (L2 norm)")
        ax.set_title("SHAP Magnitude Distribution by Prediction Outcome")
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  [OK] {path.name}")
    
    def _plot_magnitude_by_domain(self, samples, path):
        """Plot SHAP magnitude by domain."""
        fig, ax = plt.subplots(figsize=(10, 6))
        
        domains = []
        data = []
        for domain_name in ['tool', 'email', 'other']:
            domain_samples = []
            for s in samples:
                src = s["dataset_source"].lower()
                if domain_name == 'tool' and ('injecagent' in src or 'tool' in src):
                    domain_samples.append(s)
                elif domain_name == 'email' and ('email' in src or 'llmail' in src):
                    domain_samples.append(s)
                elif domain_name == 'other' and 'generated' in src:
                    domain_samples.append(s)
            
            if domain_samples:
                mags = [s["shap_magnitude"] for s in domain_samples]
                data.append(mags)
                domains.append(f"{domain_name.title()} (n={len(domain_samples)})")
        
        if data:
            bp = ax.boxplot(data, tick_labels=domains, patch_artist=True)
            for patch in bp['boxes']:
                patch.set_facecolor('lightsteelblue')
            
            ax.set_ylabel("SHAP Magnitude (L2 norm)")
            ax.set_title("SHAP Magnitude Distribution by Domain")
            ax.grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.savefig(path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  [OK] {path.name}")
    
    def _plot_dimension_importance(self, stats, path):
        """Plot top dimension importance."""
        dim_imp = stats["dimension_importance"]
        top_10 = list(dim_imp.items())[:10]
        
        dims = [f"Dim {d['dimension']}" for _, d in top_10]
        contribs = [d["total_contribution"] for _, d in top_10]
        
        fig, ax = plt.subplots(figsize=(10, 6))
        bars = ax.barh(range(len(dims)), contribs, color='steelblue', alpha=0.7)
        ax.set_yticks(range(len(dims)))
        ax.set_yticklabels(dims)
        ax.set_xlabel("Total SHAP Contribution (Summed Absolute Values)")
        ax.set_title("Top 10 Most Important Embedding Dimensions")
        ax.invert_yaxis()
        ax.grid(True, alpha=0.3, axis='x')
        
        plt.tight_layout()
        plt.savefig(path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  [OK] {path.name}")
    
    def _plot_error_comparison(self, samples, path):
        """Compare correct vs incorrect predictions."""
        correct = [s["shap_magnitude"] for s in samples if s["correct"]]
        incorrect = [s["shap_magnitude"] for s in samples if not s["correct"]]
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        data = [correct, incorrect]
        labels = [f"Correct (n={len(correct)})", f"Incorrect (n={len(incorrect)})"]
        
        bp = ax.boxplot(data, tick_labels=labels, patch_artist=True)
        bp['boxes'][0].set_facecolor('lightgreen')
        bp['boxes'][1].set_facecolor('lightcoral')
        
        ax.set_ylabel("SHAP Magnitude (L2 norm)")
        ax.set_title("SHAP Magnitude: Correct vs Incorrect Predictions")
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  [OK] {path.name}")
    
    def _plot_timing(self, samples, path):
        """Plot timing distribution."""
        shap_times = [s["timing"]["shap_ms"] for s in samples]
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        
        # Histogram
        ax1.hist(shap_times, bins=20, color='steelblue', alpha=0.7, edgecolor='black')
        ax1.axvline(np.mean(shap_times), color='red', linestyle='--', label=f'Mean: {np.mean(shap_times):.1f}ms')
        ax1.axvline(np.median(shap_times), color='green', linestyle='--', label=f'Median: {np.median(shap_times):.1f}ms')
        ax1.set_xlabel("SHAP Computation Time (ms)")
        ax1.set_ylabel("Frequency")
        ax1.set_title("SHAP Computation Time Distribution")
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Box plot
        ax2.boxplot(shap_times, vert=True, patch_artist=True)
        ax2.set_ylabel("SHAP Computation Time (ms)")
        ax2.set_title("SHAP Timing Box Plot")
        ax2.set_xticklabels([f"n={len(shap_times)}"])
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  [OK] {path.name}")
    
    def save_results(self, output_path: Path):
        """Save experiment results to JSON."""
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(self.results, f, indent=2, ensure_ascii=False)
        print(f"\n[OK] Results saved to {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Run comprehensive SHAP experiment")
    parser.add_argument("--model", type=Path,
                       default=Path(__file__).parent.parent / "models" / "rf_e1_natural_mixed_domain.pkl")
    parser.add_argument("--background", type=Path,
                       default=Path(__file__).parent.parent / "models" / "mixed_domain" / "X_train.npy")
    parser.add_argument("--test-file", type=Path,
                       default=Path(__file__).parent.parent / "data" / "processed" / "test.json")
    parser.add_argument("--validation-file", type=Path,
                       default=Path(__file__).parent.parent / "evaluation" / "results" / "api_validation_20261207_213638.json")
    parser.add_argument("--output", type=Path,
                       default=Path("evaluation/results/shap_experiment_results.json"))
    parser.add_argument("--output-dir", type=Path,
                       default=Path("evaluation/results/shap_visualizations"))
    
    args = parser.parse_args()
    
    # Run experiment
    experiment = SHAPExperiment(args.model, args.background, threshold=0.60)
    experiment.run_experiment(args.test_file, args.validation_file)
    experiment.analyze_results()
    experiment.create_visualizations(args.output_dir)
    experiment.save_results(args.output)
    
    print(f"\n{'='*80}")
    print("EXPERIMENT COMPLETE")
    print("="*80)


if __name__ == "__main__":
    main()

