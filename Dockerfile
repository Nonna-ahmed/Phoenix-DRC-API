FROM python:3.11-slim

WORKDIR /app

# Install system dependencies for pandas/numpy
RUN apt-get update && apt-get install -y \
    gcc \
    g++ \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Hardcoded port 8000 - no variables
EXPOSE 8000
CMD ["uvicorn", "congo_forecast_api:app", "--host", "0.0.0.0", "--port", "8000"]
