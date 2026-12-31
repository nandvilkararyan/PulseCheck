FROM python:3.13-slim

WORKDIR /app

# Install API dependencies first for Docker layer caching
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

# Copy only serving code, static web UI, and trained model artifact
COPY src/api.py src/live_features.py ./src/
COPY src/static/ ./src/static/
COPY models/churn_model.joblib ./models/churn_model.joblib

EXPOSE 8000

# Honor host-injected $PORT (Render, Railway, Cloud Run, HF Spaces) with 8000 default
CMD ["sh", "-c", "uvicorn src.api:app --host 0.0.0.0 --port ${PORT:-8000}"]
