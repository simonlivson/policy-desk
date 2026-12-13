FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app
COPY requirements.txt ./
RUN pip install -r requirements.txt
RUN useradd -m appuser && mkdir /app/state /app/models && chown -R appuser:appuser /app
COPY --chown=appuser:appuser . .
USER appuser
RUN python -m policy_desk.download_models
ENV POLICY_DESK_MODE=ml POLICY_DB=/app/state/policy.sqlite3
EXPOSE 8000
CMD ["sh", "-c", "uvicorn policy_desk.api:app_factory --factory --host 0.0.0.0 --port ${PORT:-8000}"]
