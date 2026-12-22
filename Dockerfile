FROM python:3.12-slim
WORKDIR /srv
ENV PYTHONUNBUFFERED=1 FASTEMBED_CACHE_PATH=/srv/.cache
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app app
COPY eval eval
COPY data data
# Télécharge le modèle d'embeddings et construit l'index pendant le build.
RUN python -m app.ingest
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
