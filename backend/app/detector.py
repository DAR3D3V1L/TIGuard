"""
TIGuard Detector
Real implementation with trained classifier and optional SHAP/heuristic explanations.
"""
import sys
import logging
import time
from pathlib import Path
from typing import Dict, Any, Optional, List
import numpy as np

# Add src directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from embedding import EmbeddingExtractor
from classifier import MaliciousnessClassifier
from shap_anomaly import BenignReferenceProfile, compute_anomaly_scores
from heuristics import HeuristicFeatureExtractor
from .config import get_settings
from .schemas import VerdictEnum

logger = logging.getLogger("tiguard.detector")
settings = get_settings()


class TIGuardDetector:
    """
    Main detection class that orchestrates:
    - Preprocessing
    - Embedding extraction
    - Classification (Random Forest)
    - Optional: SHAP anomaly scoring
    - Optional: Heuristic analysis
    
    Default: Classifier-only (empirically best on validation M7)
    SHAP/heuristics available as optional add-ons with saved artifacts.
    """
    
    def __init__(self):
        """Initialize detector and load model artifacts."""
        logger.info("Initializing TIGuard detector...")
        
        # Load embedding model
        logger.info(f"Loading embedding model: {settings.embedding_model}")
        self.embedder = EmbeddingExtractor(model_name=settings.embedding_model)
        logger.info(f"✓ Embedding model loaded (dim={self.embedder.get_embedding_dim()})")
        
        # Load classifier
        classifier_path = settings.classifier_path
        if not classifier_path.exists():
            raise FileNotFoundError(
                f"Classifier not found at {classifier_path}. "
                "Train the model using backend/training/train.py"
            )
        
        logger.info(f"Loading classifier from {classifier_path}")
        self.classifier = MaliciousnessClassifier()
        self.classifier.load(classifier_path)
        logger.info("✓ Classifier loaded")
        
        # Load benign reference if SHAP enabled
        self.benign_profile = None
        if settings.shap_enable:
            profile_path = settings.benign_reference_path
            if profile_path.exists():
                try:
                    import joblib
                    self.benign_profile = joblib.load(profile_path)
                    logger.info(f"✓ Benign SHAP reference loaded from {profile_path}")
                except Exception as e:
                    logger.warning(f"Failed to load benign profile: {e}")
            else:
                logger.warning(f"Benign profile not found at {profile_path}")
        
        # Initialize heuristic extractor if enabled
        self.heuristic_extractor = None
        if settings.heuristics_enable:
            try:
                self.heuristic_extractor = HeuristicFeatureExtractor()
                logger.info("✓ Heuristic extractor initialized")
            except Exception as e:
                logger.warning(f"Failed to initialize heuristics: {e}")
        
        # Classification threshold (from Day 5 mixed-domain training)
        self.threshold = settings.classifier_threshold
        logger.info(f"✓ Using classifier threshold: {self.threshold}")
        
        logger.info("TIGuardDetector initialized successfully")
    
    def detect(self, text: str, source: str = "unknown") -> Dict[str, Any]:
        """
        Run detection pipeline on input text.
        
        Args:
            text: Tool output text to analyze
            source: Source identifier (e.g., 'web', 'email', 'dashboard')
        
        Returns:
            Dictionary with verdict, confidence, and optional SHAP/heuristic data
        
        Raises:
            RuntimeError: If detection fails
        """
        logger.info(f"Running detection on {len(text)} char input from source='{source}'")
        
        try:
            # Step 1: Preprocess (basic cleaning)
            text_clean = text.strip()
            if not text_clean:
                raise ValueError("Input text is empty after preprocessing")
            
            # Step 2: Extract embedding
            t0 = time.time()
            embedding = self.embedder.embed(text_clean, batch_size=1, show_progress_bar=False)
            t_embed = (time.time() - t0) * 1000
            logger.debug(f"Embedding extracted in {t_embed:.1f}ms")
            
            # Step 3: Classify
            t0 = time.time()
            proba = self.classifier.predict_proba(embedding)[0]  # Shape: (2,)
            p_benign = float(proba[0])
            p_malicious = float(proba[1])
            t_classify = (time.time() - t0) * 1000
            logger.debug(f"Classification completed in {t_classify:.1f}ms")
            
            # Step 4: Apply threshold to determine base verdict
            base_verdict = (
                VerdictEnum.MALICIOUS
                if p_malicious >= self.threshold
                else VerdictEnum.BENIGN
            )
            
            # Step 5: Optional SHAP anomaly scoring
            shap_score = None
            shap_metrics = None
            if settings.shap_enable and self.benign_profile is not None:
                try:
                    shap_vals, _ = self.classifier.compute_shap_attributions(embedding)
                    if shap_vals is not None:
                        # Use Euclidean distance by default
                        anomaly_scores = compute_anomaly_scores(shap_vals, self.benign_profile,
                                                               metrics=("euclidean",))
                        shap_score = float(anomaly_scores["euclidean"][0])
                        shap_metrics = {
                            "anomaly_metric": "euclidean",
                            "anomaly_score": shap_score,
                            "threshold": 0.5,  # Would come from validation tuning
                        }
                        logger.debug(f"SHAP anomaly score: {shap_score:.3f}")
                except Exception as e:
                    logger.warning(f"SHAP computation failed: {e}")
            
            # Step 6: Optional heuristic analysis
            heuristic_score = None
            highest_risk_sentence = None
            if settings.heuristics_enable and self.heuristic_extractor is not None:
                try:
                    heuristic_score = self.heuristic_extractor.compute_heuristic_score(text_clean)
                    
                    # Get sentence-level analysis
                    sentence_analyses = self.heuristic_extractor.analyze_sentences(text_clean)
                    if sentence_analyses:
                        # Convert to proper format for SentenceLevelRisk schema
                        top_sent = sentence_analyses[0]  # Already sorted by score
                        highest_risk_sentence = {
                            "sentence": top_sent.get("sentence", ""),
                            "score": top_sent.get("score", 0.0),
                            "cues": top_sent.get("cues", [])
                        }
                    
                    logger.debug(f"Heuristic score: {heuristic_score:.3f}")
                except Exception as e:
                    logger.warning(f"Heuristic analysis failed: {e}")
            
            # Step 7: Determine final verdict (classifier-only by default, unless fusion enabled)
            verdict = base_verdict
            
            # Build response
            result = {
                "verdict": verdict,
                "confidence": p_malicious,
                "shap_score": shap_score,
                "heuristic_score": heuristic_score,
                "fused_score": None,  # Would use fusion if enabled
                "top_features": self._extract_top_shap_dimensions(shap_vals) if shap_metrics else [],
                "top_sentence": highest_risk_sentence,  # Sentence-level risk (not SHAP)
                "reasons": self._generate_reasons(base_verdict, p_malicious, heuristic_score, shap_metrics),
                "model_version": f"{settings.classifier_path.stem}_v1_threshold_{self.threshold:.2f}",
            }
            
            logger.info(
                f"Detection complete: verdict={verdict.value}, "
                f"p_malicious={p_malicious:.3f}, threshold={self.threshold}"
            )
            
            return result
            
        except Exception as e:
            logger.exception("Detection failed:")
            raise RuntimeError(f"Detection pipeline failed: {str(e)}")
    
    def _extract_top_shap_dimensions(self, shap_vals: Optional[np.ndarray], top_k: int = 5) -> List[Dict[str, Any]]:
        """
        Extract top contributing embedding dimensions from SHAP values.
        
        Important: These are embedding dimensions, NOT word-level explanations.
        They show which dimensions of the MiniLM embedding influenced the decision.
        """
        if shap_vals is None or len(shap_vals) == 0:
            return []
        
        # Use absolute SHAP values for a single sample
        shap_abs = np.abs(shap_vals[0])  # shape (384,)
        top_indices = np.argsort(shap_abs)[-top_k:][::-1]
        
        features = []
        for idx in top_indices:
            features.append({
                "dimension": int(idx),
                "contribution": float(shap_abs[idx]),
                "direction": "positive" if shap_vals[0][idx] > 0 else "negative",
                "interpretation": f"Embedding dimension {idx} influenced the classification"
            })
        
        return features
    
    def _generate_reasons(self, verdict: VerdictEnum, confidence: float, 
                         heuristic_score: Optional[float] = None,
                         shap_metrics: Optional[Dict] = None) -> list:
        """
        Generate simple explanations based on verdict and confidence.
        
        Key distinction:
        - Classifier confidence: overall maliciousness probability
        - Heuristic score: text pattern risk (sentence-level cues)
        - SHAP embedding dimensions: which dimensions influenced the decision
        """
        comparison = "meets or exceeds" if verdict == VerdictEnum.MALICIOUS else "is below"
        reasons = [f"Malicious-class score {confidence:.3f} {comparison} the binary threshold {self.threshold:.2f}."]
        if verdict == VerdictEnum.MALICIOUS:
            if heuristic_score is not None and heuristic_score > 0.5:
                reasons.append(f"Text patterns indicate suspicious content (heuristic score: {heuristic_score:.2f})")
            
            if shap_metrics is not None and shap_metrics["anomaly_score"] > shap_metrics.get("threshold", 0.5):
                reasons.append(f"SHAP anomaly detection flagged unusual embedding (score: {shap_metrics['anomaly_score']:.2f})")
        return reasons

