FROM python:3.14-slim
COPY --from=ghcr.io/astral-sh/uv:0.13.15 /uv /usr/local/bin/uv
WORKDIR /app
ENV PATH="/app/.venv/bin:$PATH" PYTHONPATH=/app/src PYTHONDONTWRITEBYTECODE=1
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project --no-cache --no-install-package nvidia-nccl-cu13
COPY src/autovalueat/ src/autovalueat/
COPY models/model.joblib models/model.joblib
COPY app.py .
RUN python -c "from autovalueat.predict import load_model; load_model()"
EXPOSE 8000
CMD ["sh", "-c", "exec uvicorn autovalueat.web:app --host 0.0.0.0 --port \"${PORT:-8000}\""]
