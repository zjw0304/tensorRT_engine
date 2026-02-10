FROM nvcr.io/nvidia/tensorrt:25.01-py3

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy project files
COPY pyproject.toml .
COPY src/ src/
COPY configs/ configs/

# Install Python dependencies
RUN pip install --no-cache-dir -e ".[all]"

# Create model directory
RUN mkdir -p models

# Expose ports
EXPOSE 8000 9090

# Health check
HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
    CMD curl -f http://localhost:8000/v2/health/live || exit 1

ENTRYPOINT ["python", "-m", "src.main"]
CMD ["--config", "configs/default.yaml"]
