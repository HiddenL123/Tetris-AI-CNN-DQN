# Resolve and record this base's immutable digest before production deployment.
ARG PYTHON_IMAGE=python:3.13.11-slim-bookworm
FROM ${PYTHON_IMAGE}
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
RUN apt-get update && apt-get install -y --no-install-recommends g++ ca-certificates tini && rm -rf /var/lib/apt/lists/*
WORKDIR /opt/tetris
COPY scripts/cloud/requirements-linux.txt /opt/tetris/requirements-linux.txt
RUN python -m pip install --no-cache-dir torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128 && \
    python -m pip install --no-cache-dir -r requirements-linux.txt && \
    python -m pip check && python -m pip freeze > /opt/python-environment.txt
COPY . /opt/tetris
RUN python -m tools.build.build_native_search --compiler g++ && \
    python -B -m unittest discover -s tests -p 'test_az_search.py' -v
# Code/dependencies remain outside the mounted volume. Work data/source is a verified bundle.
# The runtime wrapper rebuilds the native library in the work bundle before training.
ENTRYPOINT ["/usr/bin/tini", "--", "python", "-B", "-m", "tools.cloud.supervisor"]
CMD ["--config", "/workspace/tetris/run.json"]
