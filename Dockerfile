# Stage 1: Build dependencies and wheels
FROM python:3.11-slim AS builder

WORKDIR /app

# Install system build dependencies required for compiling scikit-surprise
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements file and install to user space
COPY requirements.txt .
RUN pip install --no-cache-dir --user -r requirements.txt

# Stage 2: Final lightweight runner image
FROM python:3.11-slim AS runner

WORKDIR /app

# Copy dependencies installed in builder
COPY --from=builder /root/.local /root/.local

# Copy application source files
COPY src/ /app/src/

# Copy the MLflow experiment tracking records (containing serialized model artifacts)
COPY mlruns/ /app/mlruns/

# Ensure binaries and user packages are in PATH
ENV PATH=/root/.local/bin:$PATH
ENV PYTHONUNBUFFERED=1

# Expose port 8080 for Google Cloud Run
EXPOSE 8080

# Command to serve the recommendations using FastAPI and uvicorn
CMD ["uvicorn", "src.main:app", "--host", "0.0.0.0", "--port", "8080"]
