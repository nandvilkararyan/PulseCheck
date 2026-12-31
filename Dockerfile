FROM python:3.13-slim

WORKDIR /app

# Install slim serving dependencies first for Docker layer caching
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

# Copy serving code (v2 GraphQL + bot detector + URL parser), static UI, and calibrated model
COPY src/__init__.py ./src/
COPY src/api.py src/live_features.py ./src/
COPY src/v2/__init__.py src/v2/bots.py src/v2/graphql_client.py src/v2/live_features_v2.py ./src/v2/
COPY src/static/ ./src/static/
COPY models/churn_model_v2.joblib ./models/churn_model_v2.joblib

EXPOSE 8000

# Honor host-injected $PORT (Render, Railway, Cloud Run, HF Spaces) with 8000 default
CMD ["sh", "-c", "uvicorn src.api:app --host 0.0.0.0 --port ${PORT:-8000}"]
