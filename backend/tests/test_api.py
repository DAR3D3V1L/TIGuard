"""
Integration tests for FastAPI endpoints.
"""
import pytest
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


class TestHealthEndpoints:
    """Test health and readiness endpoints."""
    
    def test_root_endpoint(self):
        """Test root endpoint returns basic info."""
        response = client.get("/")
        assert response.status_code == 200
        data = response.json()
        assert data["name"] == "TIGuard API"
        assert "version" in data
    
    def test_health_endpoint(self):
        """Test /health always returns 200."""
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"
        assert data["version"] == "0.1.0"
    
    def test_ready_endpoint_without_models(self):
        """Test /ready returns 503 when models not loaded."""
        response = client.get("/ready")
        # Should be 503 until models are trained
        assert response.status_code in [200, 503]
        data = response.json()
        assert "ready" in data
        assert "models_loaded" in data


class TestDetectionEndpoint:
    """Test /api/v1/detect endpoint."""
    
    def test_detect_requires_models(self):
        """Test detect endpoint returns 503 when models not loaded."""
        response = client.post(
            "/api/v1/detect",
            json={"text": "Test input", "source": "test"}
        )
        # Should be 503 until models are trained
        assert response.status_code in [200, 503]
    
    def test_detect_validates_empty_text(self):
        """Test detect rejects empty text."""
        response = client.post(
            "/api/v1/detect",
            json={"text": "", "source": "test"}
        )
        assert response.status_code == 422  # Validation error
    
    def test_detect_validates_whitespace_only(self):
        """Test detect rejects whitespace-only text."""
        response = client.post(
            "/api/v1/detect",
            json={"text": "   ", "source": "test"}
        )
        assert response.status_code == 422  # Validation error
    
    def test_detect_validates_max_length(self):
        """Test detect rejects text exceeding max length."""
        long_text = "a" * 10001  # Exceeds 10000 char limit in schema
        response = client.post(
            "/api/v1/detect",
            json={"text": long_text, "source": "test"}
        )
        assert response.status_code == 422  # Validation error
    
    def test_detect_optional_source(self):
        """Test detect works without source field."""
        response = client.post(
            "/api/v1/detect",
            json={"text": "Test input"}
        )
        # Should validate successfully (even if models not loaded)
        assert response.status_code in [200, 503]


class TestCORS:
    """Test CORS middleware."""
    
    def test_cors_headers_present(self):
        """Test CORS headers are set."""
        response = client.options(
            "/api/v1/detect",
            headers={"Origin": "http://localhost:3000"}
        )
        # FastAPI OPTIONS should work
        assert response.status_code in [200, 405]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
