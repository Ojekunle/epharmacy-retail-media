# Small official Python image
FROM python:3.12-slim

# LightGBM needs the OpenMP runtime on Linux
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install dependencies first: Docker caches this layer, so rebuilds are fast
# when only the code changes.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY rmds/ rmds/

# Generate data and train the model inside the image, so the image is
# self-contained and reproducible (fixed seed).
RUN python -m rmds.simulate && python -m rmds.uplift

EXPOSE 8000
CMD ["uvicorn", "rmds.api:app", "--host", "0.0.0.0", "--port", "8000"]