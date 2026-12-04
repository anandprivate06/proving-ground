# Minimal runtime image for the docker backend. Build from the repo root:
#   docker build -f docker/Dockerfile -t provingground:local .
FROM python:3.12-slim
COPY . /src
# Extras the agent needs inside the container (the sandbox has no network at run time), e.g.
#   docker build --build-arg EXTRAS='[gym]' -f docker/Dockerfile -t provingground:gym .
ARG EXTRAS=""
RUN pip install --no-cache-dir "/src${EXTRAS}" && rm -rf /src
USER 65534:65534
ENTRYPOINT []
