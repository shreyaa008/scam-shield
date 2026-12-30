# Stage 7: container for the API.
#   docker build -t scam-shield .
#   docker build --build-arg INSTALL_ML=1 -t scam-shield .     (adds PyTorch, transformers, etc.)
FROM python:3.11-slim

WORKDIR /app
ARG INSTALL_ML=0

COPY requirements.txt requirements-ml.txt ./
RUN pip install --no-cache-dir -r requirements.txt \
    && if [ "$INSTALL_ML" = "1" ]; then pip install --no-cache-dir -r requirements-ml.txt; fi

COPY pyproject.toml ./
COPY src ./src
COPY data ./data
COPY web ./web
RUN pip install --no-cache-dir -e .

# Models are trained outside the image and mounted at /app/models (see docker-compose.yml).
EXPOSE 8000
CMD ["uvicorn", "scamshield.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
