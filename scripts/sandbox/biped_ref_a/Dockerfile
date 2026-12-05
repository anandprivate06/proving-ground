# Sandbox image for the open-biped-ref-a spike (ADR-0026). Built with network access; the
# container then runs with --network none, --read-only and as uid 1000 (see
# .github/workflows/biped-ref-a-sandbox.yml). Not part of the published package.
FROM python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 PYTHONDONTWRITEBYTECODE=1
COPY requirements.txt /tmp/requirements.txt
# Every package (transitive ones included) is pinned by version and sha256; wheels only.
RUN pip install --require-hashes --no-deps --only-binary=:all: \
      --extra-index-url https://download.pytorch.org/whl/cpu -r /tmp/requirements.txt \
    && rm /tmp/requirements.txt
COPY sandbox_run.py /opt/sandbox/sandbox_run.py
COPY selftest_check_onnx.py /opt/sandbox/selftest_check_onnx.py
# The ONNX structural check must reject what it is meant to reject before any run uses it.
# -I ignores PYTHON* variables (so PYTHONOPTIMIZE cannot strip checks); never run it with -O.
# The self-test uses explicit checks, not assert, and exits non-zero on any failure.
RUN python -I /opt/sandbox/selftest_check_onnx.py /opt/sandbox/sandbox_run.py
ENV HOME=/tmp
USER 1000:1000
ENTRYPOINT ["python", "-I", "/opt/sandbox/sandbox_run.py"]
