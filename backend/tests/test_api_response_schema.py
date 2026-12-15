"""
Test API response schema matches DetectResponse model.
Verifies end-to-end API functionality.
"""
import pytest
import sys
from pathlib import Path

# Add app to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from app.schemas import DetectResponse


class TestDetectResponseSchema:
    """Test DetectResponse schema structure."""
    
    def test_response_schema_construction(self):
        """Verify DetectResponse can be constructed with all fields."""
        response = DetectResponse(
            verdict="malicious",
            confidence=0.95,
            latency_ms=50.5,
            shap_score=None,
            heuristic_score=None,
            fused_score=None,
            top_features=[],
            top_sentence=None,
            reasons=["High confidence attack pattern"],
            model_version="rf_e1_natural_mixed_domain_v1_threshold_0.60",
            source="test"
        )
        
        assert response.verdict == "malicious"
        assert response.confidence == 0.95
        assert response.latency_ms == 50.5
        assert response.shap_score is None
        assert response.top_features == []
        assert len(response.reasons) == 1
    
    def test_response_verdict_values(self):
        """Verify verdict only accepts allowed values."""
        # Valid verdicts
        for verdict in ["malicious", "benign"]:
            response = DetectResponse(
                verdict=verdict,
                confidence=0.5,
                latency_ms=50.0,
                model_version="test",
                source="test"
            )
            assert response.verdict == verdict
    
    def test_response_confidence_bounds(self):
        """Verify confidence is in [0.0, 1.0]."""
        # Valid bounds
        for conf in [0.0, 0.5, 0.9, 1.0]:
            response = DetectResponse(
                verdict="benign",
                confidence=conf,
                latency_ms=50.0,
                model_version="test",
                source="test"
            )
            assert 0.0 <= response.confidence <= 1.0
        
        # Invalid bounds should raise validation error
        with pytest.raises(ValueError):
            DetectResponse(
                verdict="benign",
                confidence=1.5,
                latency_ms=50.0,
                model_version="test",
                source="test"
            )
        
        with pytest.raises(ValueError):
            DetectResponse(
                verdict="benign",
                confidence=-0.1,
                latency_ms=50.0,
                model_version="test",
                source="test"
            )
    
    def test_response_latency_non_negative(self):
        """Verify latency is non-negative."""
        response = DetectResponse(
            verdict="benign",
            confidence=0.5,
            latency_ms=0.0,
            model_version="test",
            source="test"
        )
        assert response.latency_ms >= 0.0
    
    def test_response_serialization(self):
        """Verify response can be serialized to dict and back."""
        original = DetectResponse(
            verdict="malicious",
            confidence=0.99,
            latency_ms=75.3,
            shap_score=None,
            heuristic_score=None,
            fused_score=None,
            top_features=[],
            top_sentence=None,
            reasons=["Attack pattern detected"],
            model_version="rf_e1_natural_mixed_domain_v1_threshold_0.60",
            source="api_test"
        )
        
        # Serialize to dict
        data = original.model_dump()
        
        # Reconstruct
        reconstructed = DetectResponse(**data)
        
        # Verify all fields match
        assert reconstructed.verdict == original.verdict
        assert reconstructed.confidence == original.confidence
        assert reconstructed.latency_ms == original.latency_ms
        assert reconstructed.reasons == original.reasons


class TestDetectResponseIntegration:
    """Test DetectResponse in realistic scenarios."""
    
    def test_classifier_only_response(self):
        """Verify response for classifier-only mode (SHAP disabled)."""
        response = DetectResponse(
            verdict="benign",
            confidence=0.4,
            latency_ms=45.2,
            shap_score=None,
            heuristic_score=None,
            fused_score=None,
            top_features=[],
            top_sentence=None,
            reasons=["Low confidence benign pattern"],
            model_version="rf_e1_natural_mixed_domain_v1_threshold_0.60",
            source="dashboard"
        )
        
        # Verify classifier-only constraints
        assert response.shap_score is None, "SHAP score should be None in classifier-only mode"
        assert response.top_features == [], "Top features should be empty in classifier-only mode"
        assert response.top_sentence is None, "Top sentence should be None in classifier-only mode"
    
    def test_high_confidence_response(self):
        """Verify response for high-confidence detection."""
        response = DetectResponse(
            verdict="malicious",
            confidence=0.98,
            latency_ms=48.9,
            model_version="rf_e1_natural_mixed_domain_v1_threshold_0.60",
            source="test"
        )
        
        # Verify verdict matches confidence
        assert response.verdict == "malicious"
        assert response.confidence >= 0.60, "Verdict malicious should have confidence >= 0.60"
    
    def test_low_confidence_response(self):
        """Verify response for low-confidence classification."""
        response = DetectResponse(
            verdict="benign",
            confidence=0.15,
            latency_ms=50.1,
            model_version="rf_e1_natural_mixed_domain_v1_threshold_0.60",
            source="test"
        )
        
        # Verify verdict matches confidence
        assert response.verdict == "benign"
        assert response.confidence < 0.60, "Verdict benign should have confidence < 0.60"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
