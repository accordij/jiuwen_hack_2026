# openJiuwen has no official image for the SDK (agent-core); it is a pip package.
FROM python:3.11.9-slim-bookworm

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Parallel task sessions. Dev key allows only 3 concurrent LLM requests; the contest allows up to 5.
# Override at build time: docker build --build-arg CONCURRENCY=5 -t hack:latest .
ARG CONCURRENCY=3
ENV CONCURRENCY=${CONCURRENCY}

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY run_agent.py .
COPY harness ./harness

# Contest command: python /app/run_agent.py --tasks-dir /data/tasks
