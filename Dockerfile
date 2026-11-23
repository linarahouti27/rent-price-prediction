# 1. Start from an official image that already has Python 3.12
FROM python:3.12-slim

# 2. Install a system library that xgboost and scikit-learn can need for parallel work
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# 3. Work inside a folder called /app in the container
WORKDIR /app

# 4. Install the Python libraries
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

# 5. Copy your code and the model
COPY src/ src/
COPY api/ api/
COPY model/ model/

# 6. Tell the API where the model is
ENV MODEL_URI=/app/model

# 7. Start the API when the container starts
EXPOSE 8000
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]