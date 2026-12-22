"""FastAPI application entrypoint for the FPL Analyst system (delegates to fpl_analyst.api)."""

from fpl_analyst.api.main import app, lifespan

__all__ = ["app", "lifespan"]
