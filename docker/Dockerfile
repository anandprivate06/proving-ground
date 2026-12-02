# Minimal runtime image for the docker backend. Build from the repo root:
#   docker build -f docker/Dockerfile -t provingground:local .
FROM python:3.12-slim
COPY . /src
RUN pip install --no-cache-dir /src && rm -rf /src
USER 65534:65534
ENTRYPOINT []
