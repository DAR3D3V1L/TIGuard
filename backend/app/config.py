"""
TIGuard Configuration
Loads settings from environment variables with defaults.
"""
from pydantic_settings import BaseSettings
from pydantic import Field, field_validator
from pathlib import Path
from typing import List, Literal


class Settings(BaseSettings):
    """Application settings loaded from environment."""
    
    # API Settings
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    api_debug: bool = False
    cors_origins_str: str = "http://localhost:3000,http://127.0.0.1:3000"
    
    @property
    def cors_origins(self) -> List[str]:
        """Parse comma-separated CORS origins"""
        return [o.strip() for o in self.cors_origins_str.split(",") if o.strip()]
    
    # Paths
    backend_root: Path = Path(__file__).parent.parent
    model_dir: Path = backend_root / "models"
    data_dir: Path = backend_root / "data"
    results_dir: Path = backend_root / "results"
    
    # Model Configuration
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    classifier_path: Path = model_dir / "rf_e1_natural_mixed_domain.pkl"
    classifier_threshold: float = 0.60  # RF E1 Natural threshold (Day 5 mixed-domain training)
    shap_explainer_path: Path = model_dir / "shap_explainer.pkl"
    benign_reference_path: Path = model_dir / "benign_reference.pkl"
    
    # Inference Settings
    max_input_length: int = 8000  # characters
    embedding_batch_size: int = 32
    shap_enable: bool = False  # Disabled: M6 showed fusion underperforms (0.792 vs 0.877 F1)
    heuristics_enable: bool = False  # Disabled: using classifier-only
    fusion_enable: bool = False  # Disabled: using classifier-only
    
    # Fusion Weights (weighted fusion)
    fusion_w1: float = 0.5  # Classifier
    fusion_w2: float = 0.3  # SHAP anomaly
    fusion_w3: float = 0.2  # Heuristic
    
    # Decision Thresholds
    threshold_benign: float = 0.3   # R < τ1 → benign
    threshold_malicious: float = 0.7  # R >= τ2 → malicious
    
    # Agent policy and local audit
    audit_path: Path = Path(__file__).resolve().parents[1] / "logs" / "agent.sqlite3"
    audit_days: int = Field(default=7, ge=1)
    audit_retain_all: bool = False
    policy_mode: Literal["monitor", "review", "enforce"] = "monitor"
    policy_review: float = Field(default=0.45, ge=0, le=1)
    policy_block: float = Field(default=0.60, ge=0, le=1)
    policy_fail_open: bool = False
    explain_spans: bool = False

    # Logging
    log_level: str = "INFO"
    log_file: str = "logs/tiguard.log"
    
    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = False
        extra = "ignore"  # Ignore extra env vars


# Singleton instance
settings = Settings()


def get_settings() -> Settings:
    """Dependency injection for FastAPI."""
    return settings

