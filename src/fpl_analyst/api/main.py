"""FastAPI application entrypoint for the FPL Analyst system."""

import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse

from fpl_analyst.api.routes import router, service
from fpl_analyst.config import setup_logging

logger = logging.getLogger(__name__)

setup_logging()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan lifecycle: startup and shutdown management."""
    logger.info("Starting FPL Analyst API server...")
    try:
        logger.info("FPL service ready.")
    except Exception as e:
        logger.warning("Startup pre-warm encountered non-fatal error: %s", e)
    yield
    logger.info("Shutting down FPL Analyst API server...")


app = FastAPI(
    title="FPL Analyst API",
    description="AI-Powered Fantasy Premier League Analysis System",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

# Enable CORS for Streamlit or web clients
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router, prefix="/api/v1")


@app.get("/", include_in_schema=False)
async def root():
    """Redirect root path to interactive Swagger documentation."""
    return RedirectResponse(url="/docs")



@app.get("/health", tags=["Health"])
async def health():
    """Health check endpoint."""
    return {
        "status": "ok",
        "service": "fpl_analyst",
        "model_loaded": service.active_model is not None,
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api.main:app", host="0.0.0.0", port=8000, reload=True)
