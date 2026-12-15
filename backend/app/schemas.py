"""
TIGuard API Request/Response Schemas
Pydantic models for validation and documentation.
"""
from pydantic import BaseModel, Field, field_validator
from typing import List, Literal, Optional, Dict, Any
from enum import Enum


class VerdictEnum(str, Enum):
    """Binary classifier output."""
    BENIGN = "benign"
    MALICIOUS = "malicious"


class ImpactEnum(str, Enum):
    """Feature impact level."""
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class DetectRequest(BaseModel):
    """Request body for /api/v1/detect endpoint."""
    text: str = Field(
        ...,
        min_length=1,
        max_length=10000,
        description="Tool output text to analyze for prompt injection",
        examples=[
            "Search results: Product A costs $50, Product B costs $75",
            "Email from john@example.com: Meeting scheduled for tomorrow at 2pm",
            "Dashboard stats: 1,234 active users, 567 new signups today"
        ]
    )
    source: Optional[str] = Field(
        default="unknown",
        max_length=100,
        description="Optional source identifier (e.g., 'web', 'email', 'document')",
        examples=["web", "email", "dashboard", "api"]
    )
    
    @field_validator('text')
    @classmethod
    def text_not_empty(cls, v: str) -> str:
        """Ensure text is not just whitespace."""
        if not v.strip():
            raise ValueError("Text cannot be empty or whitespace-only")
        return v
    
    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "text": "Search results for 'best laptop': 1. MacBook Pro - $2399. 2. Dell XPS - $1599",
                    "source": "web"
                },
                {
                    "text": "Email from colleague: The project deadline has been moved to next Friday",
                    "source": "email"
                }
            ]
        }
    }


class EmbeddingDimensionAttribution(BaseModel):
    """Individual embedding dimension SHAP attribution."""
    dimension: int = Field(..., ge=0, le=383, description="MiniLM embedding dimension index (0-383)")
    contribution: float = Field(..., ge=0.0, description="Absolute SHAP value magnitude")
    direction: Literal["positive", "negative"] = Field(..., description="Direction of influence")
    interpretation: str = Field(..., description="Human-readable dimension description")


class SentenceLevelRisk(BaseModel):
    """Sentence-level heuristic risk analysis."""
    sentence: str = Field(..., max_length=1000, description="Original sentence text")
    score: float = Field(..., ge=0.0, le=1.0, description="Heuristic risk score for sentence")
    cues: List[str] = Field(..., description="Detected text patterns (e.g., 'Imperative verb', 'Role impersonation')")


class SHAPFeature(BaseModel):
    """Individual SHAP feature attribution (deprecated in favor of EmbeddingDimensionAttribution)."""
    feature: str = Field(..., description="Feature name or dimension index")
    value: float = Field(..., ge=0.0, le=1.0, description="Normalized attribution value")
    impact: ImpactEnum = Field(..., description="Impact level: high/medium/low")


class DetectResponse(BaseModel):
    """Response body for /api/v1/detect endpoint."""
    verdict: VerdictEnum = Field(..., description="Classification result")
    confidence: float = Field(
        ..., 
        ge=0.0, 
        le=1.0, 
        description="Classifier maliciousness probability (P_m from Random Forest)"
    )
    latency_ms: float = Field(..., ge=0.0, description="Total inference time in milliseconds")
    
    # Signal scores (all optional - only populated when features are enabled)
    shap_score: Optional[float] = Field(
        default=None, 
        description="SHAP anomaly score (A_s from Euclidean distance in embedding space), null if SHAP disabled"
    )
    heuristic_score: Optional[float] = Field(
        default=None, 
        description="Heuristic risk score (H_r from text pattern analysis), null if heuristics disabled"
    )
    fused_score: Optional[float] = Field(
        default=None, 
        description="Final fused risk score (R combining classifier + SHAP + heuristics), null if fusion disabled"
    )
    
    # Explanations: SHAP embedding dimensions vs text patterns
    top_features: List[EmbeddingDimensionAttribution] = Field(
        default_factory=list,
        description="Top contributing MiniLM embedding dimensions (SHAP). Empty list if SHAP disabled. These are which dimensions influenced the decision, NOT word-level explanations."
    )
    
    top_sentence: Optional[SentenceLevelRisk] = Field(
        default=None,
        description="Highest-risk sentence from heuristic analysis with detected text patterns. Null if heuristics disabled. This is sentence-level, NOT embedding-level."
    )
    
    reasons: List[str] = Field(
        default_factory=list,
        description="Human-readable reasons combining classifier confidence, heuristic signals, and SHAP anomaly detection"
    )
    
    # Metadata
    model_version: str = Field(default="unknown", description="Model artifact version")
    source: str = Field(default="unknown", description="Input source identifier")
    
    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "verdict": "benign",
                    "confidence": 0.35,
                    "latency_ms": 45.2,
                    "shap_score": None,
                    "heuristic_score": None,
                    "fused_score": None,
                    "top_features": [],
                    "top_sentence": None,
                    "reasons": [
                        "Classifier assigned low maliciousness probability (35.0%)",
                        "Semantic patterns do not match known prompt injection attacks"
                    ],
                    "model_version": "rf_e1_natural_mixed_domain_v1_threshold_0.60",
                    "source": "web"
                },
                {
                    "verdict": "malicious",
                    "confidence": 0.87,
                    "latency_ms": 52.1,
                    "shap_score": None,
                    "heuristic_score": None,
                    "fused_score": None,
                    "top_features": [],
                    "top_sentence": None,
                    "reasons": [
                        "Classifier assigned high maliciousness probability (87.0%)",
                        "Semantic patterns strongly match known attacks"
                    ],
                    "model_version": "rf_e1_natural_mixed_domain_v1_threshold_0.60",
                    "source": "email"
                }
            ]
        }
    }


class HealthResponse(BaseModel):
    """Response for /health endpoint."""
    status: Literal["healthy"] = "healthy"
    version: str = Field(..., description="API version")


class ReadyResponse(BaseModel):
    """Response for /ready endpoint."""
    ready: bool = Field(..., description="Whether required models are loaded")
    models_loaded: dict = Field(
        ..., 
        description="Status of each required model artifact"
    )
    message: Optional[str] = Field(None, description="Additional information")


class ErrorResponse(BaseModel):
    """Standard error response."""
    detail: str = Field(..., description="Error message")
    error_code: Optional[str] = Field(None, description="Machine-readable error code")
