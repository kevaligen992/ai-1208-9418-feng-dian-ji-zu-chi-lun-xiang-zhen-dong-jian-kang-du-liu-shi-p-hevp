FROM python:3.11-slim

WORKDIR /app

COPY src/ /app/src/
COPY tests/ /app/tests/
COPY configs/ /app/configs/
COPY fixtures/ /app/fixtures/
COPY docs/ /app/docs/
COPY README.md pyproject.toml requirements.txt /app/

ENV PYTHONPATH=/app/src
ENV PYTHONUNBUFFERED=1
ENV APP_DATA_DIR=/tmp/turbine_gear_health_data

EXPOSE 8000

CMD ["python3", "-m", "turbine_gear_health.cli", "serve", "--host", "0.0.0.0", "--port", "8000"]
