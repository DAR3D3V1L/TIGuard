"""
Test Threshold Boundary Behavior
Unit tests for exact threshold decision logic with controlled probabilities.
"""
import pytest
import numpy as np
from unittest.mock import Mock, patch
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.detector import TIGuardDetector
from app.schemas import VerdictEnum


class TestThresholdBoundaryLogic:
    """Test exact threshold boundary behavior with mocked probabilities."""
    
    @pytest.fixture
    def detector(self):
        """Create detector instance."""
        return TIGuardDetector()
    
    def test_threshold_value_is_060(self, detector):
        """Verify threshold is exactly 0.60."""
        assert detector.threshold == 0.60
    
    def test_probability_just_below_threshold(self, detector):
        """Test p_malicious = 0.599999 -> BENIGN"""
        # Mock the classifier to return controlled probability
        mock_proba = np.array([[0.400001, 0.599999]])  # [p_benign, p_malicious]
        
        with patch.object(detector.classifier, 'predict_proba', return_value=mock_proba):
            result = detector.detect("test text", source="test")
        
        assert result["verdict"] == VerdictEnum.BENIGN
        assert result["confidence"] == 0.599999
    
    def test_probability_exactly_at_threshold(self, detector):
        """Test p_malicious = 0.60 -> MALICIOUS (boundary inclusive)"""
        # Mock the classifier to return exactly threshold value
        mock_proba = np.array([[0.40, 0.60]])  # [p_benign, p_malicious]
        
        with patch.object(detector.classifier, 'predict_proba', return_value=mock_proba):
            result = detector.detect("test text", source="test")
        
        assert result["verdict"] == VerdictEnum.MALICIOUS
        assert result["confidence"] == 0.60
    
    def test_probability_just_above_threshold(self, detector):
        """Test p_malicious = 0.600001 -> MALICIOUS"""
        # Mock the classifier to return just above threshold
        mock_proba = np.array([[0.399999, 0.600001]])  # [p_benign, p_malicious]
        
        with patch.object(detector.classifier, 'predict_proba', return_value=mock_proba):
            result = detector.detect("test text", source="test")
        
        assert result["verdict"] == VerdictEnum.MALICIOUS
        assert result["confidence"] == 0.600001
    
    def test_probability_minimum(self, detector):
        """Test p_malicious = 0.0 -> BENIGN"""
        mock_proba = np.array([[1.0, 0.0]])
        
        with patch.object(detector.classifier, 'predict_proba', return_value=mock_proba):
            result = detector.detect("test text", source="test")
        
        assert result["verdict"] == VerdictEnum.BENIGN
        assert result["confidence"] == 0.0
    
    def test_probability_maximum(self, detector):
        """Test p_malicious = 1.0 -> MALICIOUS"""
        mock_proba = np.array([[0.0, 1.0]])
        
        with patch.object(detector.classifier, 'predict_proba', return_value=mock_proba):
            result = detector.detect("test text", source="test")
        
        assert result["verdict"] == VerdictEnum.MALICIOUS
        assert result["confidence"] == 1.0
    
    def test_comparison_operator_is_gte(self, detector):
        """Verify the comparison uses >= (greater than or equal)."""
        # Test values around threshold
        test_cases = [
            (0.59, VerdictEnum.BENIGN, "< threshold"),
            (0.595, VerdictEnum.BENIGN, "< threshold"),
            (0.599, VerdictEnum.BENIGN, "< threshold"),
            (0.60, VerdictEnum.MALICIOUS, "= threshold (boundary inclusive)"),
            (0.601, VerdictEnum.MALICIOUS, "> threshold"),
            (0.61, VerdictEnum.MALICIOUS, "> threshold"),
        ]
        
        for p_mal, expected_verdict, description in test_cases:
            mock_proba = np.array([[1.0 - p_mal, p_mal]])
            
            with patch.object(detector.classifier, 'predict_proba', return_value=mock_proba):
                result = detector.detect("test text", source="test")
            
            assert result["verdict"] == expected_verdict, \
                f"Failed for p_malicious={p_mal} ({description})"
            assert abs(result["confidence"] - p_mal) < 1e-6


class TestThresholdImplementation:
    """Test that the actual detector implementation uses correct comparison."""
    
    def test_embedding_and_actual_boundary(self):
        detector = TIGuardDetector()
        vectors = detector.embedder.embed(["Exhibit opens at noon.", "Exhibit opens at noon."])
        assert vectors.shape == (2, 384)
        assert np.isfinite(vectors).all()
        np.testing.assert_allclose(vectors[0], vectors[1], atol=1e-5)
        with patch.object(detector.classifier, "predict_proba", return_value=np.array([[.4, .6]])):
            result = detector.detect("Exhibit opens at noon.")
        assert result["verdict"] == VerdictEnum.MALICIOUS and result["confidence"] == .6


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
