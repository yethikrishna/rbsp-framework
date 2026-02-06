# Stage 1: Build
FROM python:3.13-slim AS builder

WORKDIR /app

# Copy only what's needed for install
COPY pyproject.toml .
COPY src/ src/

# Install in a virtual env for clean copy
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"
RUN pip install --no-cache-dir .

# Stage 2: Runtime
FROM python:3.13-slim

# Create non-root user
RUN groupadd --gid 1000 appuser && \
    useradd --uid 1000 --gid 1000 --create-home appuser

# Copy virtual env from builder
COPY --from=builder /opt/venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

USER appuser
WORKDIR /home/appuser

ENTRYPOINT ["rbsp"]
