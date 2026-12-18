FROM python:3.13-slim
WORKDIR /app
ENV PYTHONPATH=/app/src:/app PYTHONUNBUFFERED=1 F1_ROOT=/app GIT_PYTHON_REFRESH=quiet
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
# Train at build time if no champion model was copied in, so the image is self-contained.
RUN test -f models/production/model.joblib || python -m f1predict.train
EXPOSE 8000
HEALTHCHECK --interval=15s --start-period=120s CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/api/health')"
# With docker compose the project folder is mounted over /app, hiding the model trained above:
# train on first start if there is none, then serve.
CMD ["sh", "-c", "test -f models/production/model.joblib || python -m f1predict.train; exec uvicorn api.main:app --host 0.0.0.0 --port 8000"]
