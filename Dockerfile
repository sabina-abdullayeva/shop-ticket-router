FROM python:3.11.16-slim@sha256:e41613d42d4891e4930f79523f93f81bbc7632584ec65e36ab055f41a800b41e
WORKDIR /srv
# Сервису нужна только часть зависимостей. Версии берутся из requirements.txt.
COPY requirements.txt .
RUN pip install --no-cache-dir -c requirements.txt fastapi uvicorn joblib scikit-learn onnxruntime tokenizers
COPY data/minilm/ data/minilm/
COPY app/ app/
# Папка выпуска: model.joblib и release.json
ARG MODEL_DIR
COPY ${MODEL_DIR}/ model/
ARG GIT_COMMIT=unknown
ENV GIT_COMMIT=${GIT_COMMIT} MODEL_PATH=/srv/model/model.joblib PYTHONUNBUFFERED=1
LABEL org.opencontainers.image.revision=${GIT_COMMIT}
RUN useradd --no-create-home --uid 10001 router
USER router
EXPOSE 8000
# /version отвечает 503, если модель не загрузилась
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
  CMD ["python", "-c", "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/version', timeout=4)"]
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
