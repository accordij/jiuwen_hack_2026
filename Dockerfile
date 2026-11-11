# openJiuwen has no official image for the SDK (agent-core); it is a pip package.
FROM python:3.11.9-slim-bookworm

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# How many tasks run at once is chosen when the container starts: PARALLEL_MODE=step, 3, or 5.
# The dev key allows 3 concurrent LLM requests. The contest allows 5.

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY run_agent.py .
COPY harness ./harness

# Contest command: python /app/run_agent.py --tasks-dir /data/tasks
