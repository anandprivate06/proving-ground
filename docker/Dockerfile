# Minimal runtime image for the docker backend. Build from the repo root:
#   docker build -f docker/Dockerfile -t provingground:local .
FROM python:3.15-slim
COPY . /src
# Extras the agent needs inside the container (the sandbox has no network at run time), e.g.
#   docker build --build-arg EXTRAS='[gym]' -f docker/Dockerfile -t provingground:gym .
# EXTRAS is an operator-only build argument (never take it from untrusted input); it is
# checked against a strict pattern before it reaches pip.
ARG EXTRAS=""
RUN if [ -n "$EXTRAS" ] && ! printf '%s' "$EXTRAS" | grep -Eq '^\[[a-z0-9_,-]+\]$'; then \
        echo "invalid EXTRAS: expected something like [gym]" >&2; exit 1; fi \
    && pip install --no-cache-dir "/src${EXTRAS}" && rm -rf /src
USER 65534:65534
ENTRYPOINT []
