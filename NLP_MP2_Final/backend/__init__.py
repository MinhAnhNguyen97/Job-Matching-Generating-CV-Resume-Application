"""
Backend package exposing the FastAPI app.

Allows running either:
    uvicorn backend.main:app  (preferred)
or uvicorn backend:app       (backwards compatibility)
"""

from .main import app  # noqa: F401  (re-export for uvicorn)
