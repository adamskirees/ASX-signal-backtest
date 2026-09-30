# Container for Cloud Run Jobs. The job's arguments choose what runs, e.g.
#   scan --strategy weekly_long --update --notify discord ifttt
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    ASX_CONFIG_DIR=/app/config \
    ASX_DATA_DIR=/tmp/data \
    ASX_REPORTS_DIR=/tmp/reports

WORKDIR /app
COPY pyproject.toml ./
COPY src ./src
RUN pip install --no-cache-dir .
COPY config ./config

ENTRYPOINT ["python", "-m", "asx_signals"]
CMD ["scan", "--strategy", "weekly_long", "--update"]
