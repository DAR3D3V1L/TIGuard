"""
TIGuard FastAPI Application
Main entrypoint for the detection API.
"""
import time
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import logging
from pathlib import Path

from .runtime import make_guard, journal
from .policy import Policy
from .config import get_settings
from .schemas import (
    DetectRequest, DetectResponse, HealthResponse, 
    ReadyResponse, ErrorResponse, VerdictEnum
)

# Configure logging
settings = get_settings()
logging.basicConfig(
    level=getattr(logging, settings.log_level),
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger("tiguard")

# Global state for models (loaded at startup)
app_state = {
    "models_loaded": False,
    "detector": None,
    "startup_time": None,
}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup and shutdown events."""
    # Startup: Load models
    app_state["startup_time"] = time.time()
    logger.info("TIGuard API starting up...")
    
    # Check if model artifacts exist
    classifier_exists = settings.classifier_path.exists()
    shap_exists = settings.shap_explainer_path.exists() if settings.shap_enable else True
    
    if classifier_exists and shap_exists:
        try:
            # Import detector here to avoid circular imports
            from .detector import TIGuardDetector
            app_state["detector"] = TIGuardDetector()
            app_state["models_loaded"] = True
            logger.info("✓ All model artifacts loaded successfully")
        except Exception as e:
            logger.error(f"✗ Failed to load models: {e}")
            app_state["models_loaded"] = False
    else:
        missing = []
        if not classifier_exists:
            missing.append(str(settings.classifier_path))
        if not shap_exists:
            missing.append(str(settings.shap_explainer_path))
        logger.warning(f"✗ Model artifacts not found: {', '.join(missing)}")
        logger.warning("API will return 503 for /api/v1/detect until models are trained")
    
    yield
    
    # Shutdown
    logger.info("TIGuard API shutting down...")
    app_state["detector"] = None


# Create FastAPI app
app = FastAPI(
    title="TIGuard API",
    description=(
        "Lightweight, explainability-augmented indirect prompt injection detection "
        "for tool-integrated LLM agents. Built on MiniLM embeddings, Random Forest "
        "binary classification."
    ),
    version="0.1.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Exception handlers
@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc):
    """Convert HTTPException to ErrorResponse format."""
    return JSONResponse(
        status_code=exc.status_code,
        content={"detail": exc.detail, "error_code": None}
    )


@app.exception_handler(Exception)
async def general_exception_handler(request, exc):
    """Catch-all for unexpected errors."""
    logger.exception("Unhandled exception:")
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "detail": "Internal server error. See logs for details.",
            "error_code": "INTERNAL_ERROR"
        }
    )


# Health & Readiness Endpoints
@app.get(
    "/health",
    response_model=HealthResponse,
    tags=["Status"],
    summary="Health check"
)
async def health():
    """
    Always returns 200 if the API is running.
    Does not check model availability.
    """
    return HealthResponse(status="healthy", version="0.1.0")


@app.get(
    "/ready",
    response_model=ReadyResponse,
    tags=["Status"],
    summary="Readiness check"
)
async def ready():
    """
    Returns 200 if required model artifacts are loaded.
    Returns 503 if models are missing or failed to load.
    
    Only classifier is required for classifier-only mode (SHAP disabled).
    """
    # Check only required artifacts based on enabled features
    models_status = {
        "classifier": settings.classifier_path.exists(),
    }
    
    # SHAP artifacts only required if SHAP is enabled
    if settings.shap_enable:
        models_status["shap_explainer"] = settings.shap_explainer_path.exists()
        models_status["benign_reference"] = settings.benign_reference_path.exists()
    
    ready_state = all(models_status.values()) and app_state["models_loaded"]
    
    if not ready_state:
        missing = [k for k, v in models_status.items() if not v]
        message = (
            f"Model artifacts missing or failed to load: {', '.join(missing)}. "
            "Train models using backend/training/train.py before starting the API."
        )
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={
                "ready": False,
                "models_loaded": models_status,
                "message": message
            }
        )
    
    # Add mode information to response
    mode_info = "classifier-only" if not settings.shap_enable else "classifier+shap"
    
    return ReadyResponse(
        ready=True,
        models_loaded=models_status,
        message=f"All systems operational ({mode_info})"
    )


# Detection Endpoint
@app.post(
    "/api/v1/detect",
    response_model=DetectResponse,
    tags=["Detection"],
    summary="Detect indirect prompt injection",
    responses={
        200: {"description": "Detection completed successfully"},
        400: {"model": ErrorResponse, "description": "Invalid input"},
        503: {"model": ErrorResponse, "description": "Models not ready"},
    }
)
def detect(request: DetectRequest) -> DetectResponse:
    """
    Analyze tool output text for indirect prompt injection.
    
    Returns a binary verdict (benign/malicious) with:
    - Classifier confidence score
    - SHAP anomaly score (if enabled)
    - Heuristic risk score (if enabled)
    - Top contributing features
    - Human-readable reasons
    - Inference latency
    
    **Important**: This endpoint returns 503 if model artifacts are not loaded.
    Train models using `backend/training/train.py` before using this endpoint.
    """
    # Check if models are ready
    if not app_state["models_loaded"] or app_state["detector"] is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                "Detection models not loaded. Train models using "
                "backend/training/train.py before starting the API."
            )
        )
    
    # Validate input length
    if len(request.text) > settings.max_input_length:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Input text exceeds maximum length of {settings.max_input_length} characters"
        )
    
    # Run detection
    try:
        guard = make_guard(app_state["detector"])
        guard.policy = Policy()  # Scanner endpoint is observational in every deployment.
        event, result = guard.assess(request.source or "unknown", request.text)
        if event["error"]:
            raise RuntimeError(event["error"])
        latency_ms = event["latency_ms"]

        return DetectResponse(
            verdict=result["verdict"],
            confidence=result["confidence"],
            latency_ms=latency_ms,
            shap_score=result.get("shap_score"),
            heuristic_score=result.get("heuristic_score"),
            fused_score=result.get("fused_score"),
            top_features=result.get("top_features", []),
            reasons=result.get("reasons", []),
            model_version=result.get("model_version", "unknown"),
            top_sentence=result.get("top_sentence"),
            source=request.source or "unknown"
        )
    except Exception as e:
        logger.exception("Detection failed:")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Detection failed: {str(e)}"
        )


@app.get("/api/v1/events", tags=["Monitoring"])
def events():
    """Retained aggregate statistics and the 50 most recent redacted events."""
    return journal().summary()


@app.post("/api/v1/events/{event_id}/false-positive", tags=["Monitoring"])
def feedback(event_id: str):
    if not journal().feedback(event_id):
        raise HTTPException(404, "Malicious event unavailable")
    return {"recorded": True}


# Root endpoint
@app.get("/", tags=["Status"])
async def root():
    """API root with basic information."""
    return {
        "name": "TIGuard API",
        "version": "0.1.0",
        "status": "operational",
        "docs": "/docs",
        "health": "/health",
        "ready": "/ready",
        "endpoints": {
            "detect": "POST /api/v1/detect"
        }
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "app.main:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=settings.api_debug
    )
