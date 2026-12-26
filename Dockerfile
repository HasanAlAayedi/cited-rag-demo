FROM python:3.13-slim
WORKDIR /srv
RUN useradd -m app && chown app /srv
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
USER app
COPY --chown=app . .
# Download the embedding model and index the samples now, so the app starts fast.
RUN python -c "from app import config, main; from app.embeddings import embed; from app.store import Store; config.DATA_DIR.mkdir(exist_ok=True); main.load_samples(Store(embed, config.DATA_DIR / 'chroma'))"
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
