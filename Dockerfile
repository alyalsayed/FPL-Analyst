# Multi-purpose Dockerfile for FPL AI Analyst (API Backend & Streamlit Dashboard)
FROM python:3.12-slim

# Install system dependencies (C compilers for LightGBM/XGBoost, libpq for PostgreSQL)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libgomp1 \
    libpq-dev \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install uv for fast Python package management
COPY --from=ghcr.io/astral-sh/uv:latest /uv /bin/uv

WORKDIR /app

# Copy dependency specifications
COPY pyproject.toml uv.lock ./

# Install Python dependencies using uv
RUN uv sync --frozen --no-dev --no-install-project

# Copy application source code
COPY . .

# Set environment paths and defaults
ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    LOG_LEVEL=INFO \
    CACHE_DIR=/app/cache \
    MODEL_DIR=/app/saved_models

# Expose FastAPI (8000) and Streamlit (8501) ports
EXPOSE 8000 8501

# Default command launches FastAPI backend
CMD ["uv", "run", "uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
