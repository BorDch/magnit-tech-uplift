FROM python:3.11-slim

WORKDIR /app

ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ src/
COPY artifacts/model.joblib artifacts/model.joblib

CMD ["python", "-m", "src.predict", "--test", "/app/data/test.parquet", "--model", "/app/artifacts/model.joblib", "--out", "/app/output/predictions.csv"]