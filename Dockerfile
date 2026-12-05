FROM python:3.13.18-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONHASHSEED=0 \
    PYTHONPATH=/app/src \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    MPLCONFIGDIR=/tmp/mpl

WORKDIR /app

# Exact, fully resolved lock; --no-deps means nothing outside the lock can be installed.
COPY requirements.lock .
RUN pip install --no-deps -r requirements.lock

COPY pyproject.toml README.md SUBMISSION.md Makefile ./
COPY src ./src
COPY tests ./tests
COPY examples ./examples

# Default: full pipeline on the deterministic sample market -> /app/artifacts
CMD ["python", "-m", "illiquid", "run", "--out", "/app/artifacts"]
