"""
TIGuard API Application Package
"""
from .config import get_settings
from .main import app

__version__ = "0.1.0"
__all__ = ["app", "get_settings"]
