# Use official Python image
FROM python:3.11-slim

# Set working directory
WORKDIR /app

# Install system dependencies (needed for pandas/numpy)
RUN apt-get update && apt-get install -y \
    gcc \
    g++ \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first (for caching)
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy all project files
COPY . .

# Expose port (Railway sets PORT env var)
ENV PORT=8000
EXPOSE 8000

# Start the app
CMD ["sh", "-c", "uvicorn congo_forecast_api:app --host 0.0.0.0 --port ${PORT}"]
