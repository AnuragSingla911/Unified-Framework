# Multi-stage Dockerfile for LLM Evaluation Framework

# Stage 1: Base image with dependencies
FROM python:3.11-slim as base

# Set working directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    build-essential \
    curl \
    git \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first for better caching
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Stage 2: Development image
FROM base as development

# Install development dependencies
RUN pip install --no-cache-dir \
    pytest-watch \
    ipython \
    jupyter

# Copy the entire codebase
COPY . .

# Install package in editable mode
RUN pip install -e .

# Expose Jupyter port (optional)
EXPOSE 8888

# Default command for development
CMD ["bash"]

# Stage 3: Production image
FROM base as production

# Copy only necessary files
COPY llm_eval/ /app/llm_eval/
COPY configs/ /app/configs/
COPY setup.py pyproject.toml ./

# Install package
RUN pip install --no-cache-dir .

# Create non-root user
RUN useradd -m -u 1000 llmeval && \
    chown -R llmeval:llmeval /app

# Create directories for data and results
RUN mkdir -p /app/data /app/runs && \
    chown -R llmeval:llmeval /app/data /app/runs

USER llmeval

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD python -c "import llm_eval; print('OK')" || exit 1

# Default command
CMD ["llm-eval", "--help"]

# Stage 4: Dashboard/Web server
FROM production as dashboard

USER root

# Install nginx for serving dashboards
RUN apt-get update && apt-get install -y nginx && \
    rm -rf /var/lib/apt/lists/*

# Copy nginx configuration
COPY docker/nginx.conf /etc/nginx/nginx.conf

EXPOSE 80

CMD ["nginx", "-g", "daemon off;"]

