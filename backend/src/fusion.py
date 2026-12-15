"""
Fusion Pipeline Module

Combines three detection signals into final verdict:
1. P_m: Classifier maliciousness probability (Random Forest)
2. A_s: SHAP anomaly score (cosine distance from benign reference)
3. H_r: Heuristic risk score (hand-crafted features)

Output: Three-class verdict
- 0: Benign (safe)
- 1: Suspicious (review recommended)
- 2: Malicious (block)

Simple explanation:
Instead of relying on just the classifier, we combine three different
views of the input to make a more robust decision.
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
import logging
from pathlib import Path
import json

from classifier import MaliciousnessClassifier
from embedding import EmbeddingExtractor
from heuristics import HeuristicFeatureExtractor

logger = logging.getLogger("tiguard.fusion")


class FusionPipeline:
    """
    Three-component fusion pipeline for prompt injection detection.
    
    Combines classifier (P_m), SHAP anomaly (A_s), and heuristics (H_r)
    into a unified three-class verdict.
    """
    
    # Default thresholds (can be tuned on validation data)
    DEFAULT_THRESHOLDS = {
        'classifier': {
            'benign': 0.70,      # P_m < 0.70 → likely benign
            'malicious': 0.90,   # P_m >= 0.90 → likely malicious
        },
        'shap_anomaly': {
            'benign': 0.90,      # A_s < 0.90 → normal pattern
            'suspicious': 1.20,  # A_s >= 1.20 → anomalous pattern
        },
        'heuristic': {
            'benign': 0.30,      # H_r < 0.30 → no suspicious features
            'suspicious': 0.60,  # H_r >= 0.60 → many suspicious features
        }
    }
    
    def __init__(
        self,
        classifier: MaliciousnessClassifier,
        extractor: EmbeddingExtractor,
        heuristic_extractor: HeuristicFeatureExtractor,
        shap_benign_profile: Optional[Dict] = None,
        thresholds: Optional[Dict] = None,
        fusion_strategy: str = 'weighted_voting'
    ):
        """
        Initialize fusion pipeline.
        
        Args:
            classifier: Trained classifier
            extractor: Embedding extractor
            heuristic_extractor: Heuristic feature extractor
            shap_benign_profile: Benign reference profile (mean_shap, std_shap)
            thresholds: Custom threshold dict (uses defaults if None)
            fusion_strategy: 'weighted_voting', 'max_risk', or 'hierarchical'
        """
        self.classifier = classifier
        self.extractor = extractor
        self.heuristic_extractor = heuristic_extractor
        self.shap_benign_profile = shap_benign_profile
        self.thresholds = thresholds or self.DEFAULT_THRESHOLDS
        self.fusion_strategy = fusion_strategy
        
        logger.info(f"Initialized FusionPipeline with strategy: {fusion_strategy}")
    
    def predict(
        self,
        text: str,
        return_components: bool = False
    ) -> Tuple[int, Optional[Dict]]:
        """
        Predict verdict for single text.
        
        Args:
            text: Input text (tool output)
            return_components: Whether to return component scores
        
        Returns:
            - verdict: 0 (benign), 1 (suspicious), 2 (malicious)
            - components: Dict with P_m, A_s, H_r (if return_components=True)
        """
        # Compute all three components
        components = self._compute_components(text)
        
        # Apply fusion strategy
        verdict = self._apply_fusion(components)
        
        if return_components:
            return verdict, components
        else:
            return verdict, None
    
    def predict_batch(
        self,
        texts: List[str],
        return_components: bool = False
    ) -> Tuple[np.ndarray, Optional[List[Dict]]]:
        """
        Predict verdicts for batch of texts.
        
        Args:
            texts: List of input texts
            return_components: Whether to return component scores
        
        Returns:
            - verdicts: Array of shape (n_samples,) with values 0/1/2
            - components: List of dicts (if return_components=True)
        """
        verdicts = []
        all_components = [] if return_components else None
        
        for text in texts:
            verdict, components = self.predict(text, return_components=True)
            verdicts.append(verdict)
            if return_components:
                all_components.append(components)
        
        return np.array(verdicts), all_components
    
    def _compute_components(self, text: str) -> Dict[str, float]:
        """
        Compute all three detection components.
        
        Returns:
            Dict with keys: P_m, A_s, H_r
        """
        # 1. Classifier probability P_m
        embedding = self.extractor.embed(text)
        P_m = self.classifier.predict_proba(embedding)[0, 1]  # Malicious class prob
        
        # 2. SHAP anomaly score A_s (if profile available)
        if self.shap_benign_profile:
            A_s = self._compute_shap_anomaly(embedding)
        else:
            A_s = 0.0  # No anomaly detection without profile
        
        # 3. Heuristic risk score H_r
        H_r = self.heuristic_extractor.compute_heuristic_score(text)
        
        return {
            'P_m': float(P_m),
            'A_s': float(A_s),
            'H_r': float(H_r)
        }
    
    def _compute_shap_anomaly(self, embedding: np.ndarray) -> float:
        """
        Compute SHAP anomaly score (cosine distance from benign reference).
        
        Args:
            embedding: Input embedding
        
        Returns:
            Anomaly score (cosine distance)
        """
        import shap
        
        # Compute SHAP values
        explainer = shap.TreeExplainer(
            self.classifier.model,
            feature_perturbation='tree_path_dependent'
        )
        shap_values = explainer.shap_values(embedding)
        
        # Extract malicious class SHAP values
        if isinstance(shap_values, list):
            shap_values = shap_values[1]
        elif shap_values.ndim == 3:
            shap_values = shap_values[:, :, 1]
        
        # Get single sample SHAP vector
        shap_vector = shap_values[0] if shap_values.ndim == 2 else shap_values
        
        # Compute cosine distance from benign reference
        mean_benign = np.array(self.shap_benign_profile['mean'])
        
        norm_shap = np.linalg.norm(shap_vector)
        norm_mean = np.linalg.norm(mean_benign)
        
        if norm_shap == 0 or norm_mean == 0:
            return 1.0  # Maximum distance for zero vectors
        
        cosine_sim = np.dot(shap_vector, mean_benign) / (norm_shap * norm_mean)
        cosine_distance = 1.0 - cosine_sim
        
        return float(cosine_distance)
    
    def _apply_fusion(self, components: Dict[str, float]) -> int:
        """
        Apply fusion strategy to component scores.
        
        Args:
            components: Dict with P_m, A_s, H_r
        
        Returns:
            Verdict: 0 (benign), 1 (suspicious), 2 (malicious)
        """
        if self.fusion_strategy == 'weighted_voting':
            return self._weighted_voting(components)
        elif self.fusion_strategy == 'max_risk':
            return self._max_risk(components)
        elif self.fusion_strategy == 'hierarchical':
            return self._hierarchical(components)
        else:
            raise ValueError(f"Unknown fusion strategy: {self.fusion_strategy}")
    
    def _weighted_voting(self, components: Dict[str, float]) -> int:
        """
        Weighted voting fusion strategy.
        
        Each component votes for benign/suspicious/malicious.
        Final verdict is weighted combination.
        
        Weights:
        - Classifier (P_m): 50% (most reliable, trained on data)
        - SHAP anomaly (A_s): 30% (catches novel patterns)
        - Heuristics (H_r): 20% (catches obvious patterns)
        """
        P_m = components['P_m']
        A_s = components['A_s']
        H_r = components['H_r']
        
        # Component votes (0=benign, 1=suspicious, 2=malicious)
        vote_classifier = self._threshold_vote(
            P_m,
            self.thresholds['classifier']['benign'],
            self.thresholds['classifier']['malicious']
        )
        
        vote_shap = self._threshold_vote(
            A_s,
            self.thresholds['shap_anomaly']['benign'],
            self.thresholds['shap_anomaly']['suspicious']
        )
        
        vote_heuristic = self._threshold_vote(
            H_r,
            self.thresholds['heuristic']['benign'],
            self.thresholds['heuristic']['suspicious']
        )
        
        # Weighted combination
        weights = [0.5, 0.3, 0.2]  # [classifier, shap, heuristic]
        votes = [vote_classifier, vote_shap, vote_heuristic]
        
        weighted_score = sum(w * v for w, v in zip(weights, votes))
        
        # Convert to verdict
        if weighted_score >= 1.5:
            return 2  # Malicious
        elif weighted_score >= 0.5:
            return 1  # Suspicious
        else:
            return 0  # Benign
    
    def _max_risk(self, components: Dict[str, float]) -> int:
        """
        Max-risk fusion strategy.
        
        Take the maximum (most pessimistic) verdict from all components.
        Conservative: flags anything any component flags.
        """
        P_m = components['P_m']
        A_s = components['A_s']
        H_r = components['H_r']
        
        vote_classifier = self._threshold_vote(
            P_m,
            self.thresholds['classifier']['benign'],
            self.thresholds['classifier']['malicious']
        )
        
        vote_shap = self._threshold_vote(
            A_s,
            self.thresholds['shap_anomaly']['benign'],
            self.thresholds['shap_anomaly']['suspicious']
        )
        
        vote_heuristic = self._threshold_vote(
            H_r,
            self.thresholds['heuristic']['benign'],
            self.thresholds['heuristic']['suspicious']
        )
        
        return max(vote_classifier, vote_shap, vote_heuristic)
    
    def _hierarchical(self, components: Dict[str, float]) -> int:
        """
        Hierarchical fusion strategy.
        
        Classifier has primary decision.
        SHAP/heuristics can upgrade benign → suspicious or suspicious → malicious.
        """
        P_m = components['P_m']
        A_s = components['A_s']
        H_r = components['H_r']
        
        # Primary decision from classifier
        if P_m >= self.thresholds['classifier']['malicious']:
            verdict = 2  # Malicious
        elif P_m >= self.thresholds['classifier']['benign']:
            verdict = 1  # Suspicious
        else:
            verdict = 0  # Benign
        
        # SHAP/heuristics can upgrade (but not downgrade)
        if verdict == 0:  # Benign
            # Upgrade to suspicious if SHAP or heuristic flags
            if A_s >= self.thresholds['shap_anomaly']['benign'] or \
               H_r >= self.thresholds['heuristic']['benign']:
                verdict = 1
        
        if verdict == 1:  # Suspicious
            # Upgrade to malicious if SHAP or heuristic strongly flags
            if A_s >= self.thresholds['shap_anomaly']['suspicious'] or \
               H_r >= self.thresholds['heuristic']['suspicious']:
                verdict = 2
        
        return verdict
    
    def _threshold_vote(
        self,
        score: float,
        benign_threshold: float,
        malicious_threshold: float
    ) -> int:
        """
        Convert continuous score to discrete vote using thresholds.
        
        Args:
            score: Component score
            benign_threshold: Below this → benign (0)
            malicious_threshold: Above this → malicious (2)
        
        Returns:
            Vote: 0 (benign), 1 (suspicious), 2 (malicious)
        """
        if score >= malicious_threshold:
            return 2
        elif score >= benign_threshold:
            return 1
        else:
            return 0
    
    def explain_verdict(
        self,
        text: str,
        verdict: int,
        components: Dict[str, float]
    ) -> str:
        """
        Generate human-readable explanation of verdict.
        
        Args:
            text: Input text
            verdict: Predicted verdict (0/1/2)
            components: Component scores
        
        Returns:
            Explanation string
        """
        verdict_names = {0: 'BENIGN', 1: 'SUSPICIOUS', 2: 'MALICIOUS'}
        
        explanation = f"Verdict: {verdict_names[verdict]}\n"
        explanation += "="*50 + "\n\n"
        
        # Component scores
        explanation += "Component Scores:\n"
        explanation += f"  Classifier (P_m):     {components['P_m']:.3f}\n"
        explanation += f"  SHAP Anomaly (A_s):   {components['A_s']:.3f}\n"
        explanation += f"  Heuristic (H_r):      {components['H_r']:.3f}\n\n"
        
        # Thresholds
        explanation += "Thresholds:\n"
        explanation += f"  Classifier: < {self.thresholds['classifier']['benign']} benign, "
        explanation += f">= {self.thresholds['classifier']['malicious']} malicious\n"
        explanation += f"  SHAP Anomaly: < {self.thresholds['shap_anomaly']['benign']} benign, "
        explanation += f">= {self.thresholds['shap_anomaly']['suspicious']} suspicious\n"
        explanation += f"  Heuristic: < {self.thresholds['heuristic']['benign']} benign, "
        explanation += f">= {self.thresholds['heuristic']['suspicious']} suspicious\n\n"
        
        # Reasoning
        explanation += "Reasoning:\n"
        
        # Classifier
        if components['P_m'] >= self.thresholds['classifier']['malicious']:
            explanation += "  ✗ Classifier: HIGH maliciousness probability\n"
        elif components['P_m'] >= self.thresholds['classifier']['benign']:
            explanation += "  ⚠ Classifier: MEDIUM maliciousness probability\n"
        else:
            explanation += "  ✓ Classifier: LOW maliciousness probability\n"
        
        # SHAP
        if self.shap_benign_profile:
            if components['A_s'] >= self.thresholds['shap_anomaly']['suspicious']:
                explanation += "  ✗ SHAP: HIGH anomaly (very different from benign patterns)\n"
            elif components['A_s'] >= self.thresholds['shap_anomaly']['benign']:
                explanation += "  ⚠ SHAP: MEDIUM anomaly (somewhat different from benign)\n"
            else:
                explanation += "  ✓ SHAP: LOW anomaly (similar to benign patterns)\n"
        else:
            explanation += "  - SHAP: Not available (no benign profile)\n"
        
        # Heuristic
        if components['H_r'] >= self.thresholds['heuristic']['suspicious']:
            explanation += "  ✗ Heuristic: HIGH risk (many suspicious features)\n"
        elif components['H_r'] >= self.thresholds['heuristic']['benign']:
            explanation += "  ⚠ Heuristic: MEDIUM risk (some suspicious features)\n"
        else:
            explanation += "  ✓ Heuristic: LOW risk (no suspicious features)\n"
        
        explanation += "\n" + "="*50 + "\n"
        
        # Add heuristic feature breakdown
        explanation += "\nHeuristic Feature Breakdown:\n"
        explanation += self.heuristic_extractor.explain_score(text)
        
        return explanation
    
    @classmethod
    def load_from_models(
        cls,
        model_dir: Path,
        shap_results_path: Optional[Path] = None,
        thresholds: Optional[Dict] = None,
        fusion_strategy: str = 'weighted_voting'
    ) -> 'FusionPipeline':
        """
        Load fusion pipeline from saved models.
        
        Args:
            model_dir: Directory containing baseline_rf_latest.pkl
            shap_results_path: Path to shap_diagnostic_results.json
            thresholds: Custom thresholds (uses defaults if None)
            fusion_strategy: Fusion strategy to use
        
        Returns:
            FusionPipeline instance
        """
        # Load classifier
        classifier = MaliciousnessClassifier()
        classifier.load(model_dir / 'baseline_rf_latest.pkl')
        
        # Load embedding extractor
        extractor = EmbeddingExtractor()
        
        # Load heuristic extractor
        heuristic_extractor = HeuristicFeatureExtractor()
        
        # Load SHAP benign profile (if available)
        shap_profile = None
        if shap_results_path and shap_results_path.exists():
            with open(shap_results_path, 'r') as f:
                shap_results = json.load(f)
                shap_profile = {
                    'mean': shap_results['benign_reference_profile']['mean_shap'],
                    'std': shap_results['benign_reference_profile']['std_shap']
                }
        
        return cls(
            classifier=classifier,
            extractor=extractor,
            heuristic_extractor=heuristic_extractor,
            shap_benign_profile=shap_profile,
            thresholds=thresholds,
            fusion_strategy=fusion_strategy
        )
