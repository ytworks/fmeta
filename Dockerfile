# The official fmeta image: the environment of conda-linux-64.lock (OpenMM with CUDA and OpenCL,
# NVIDIA's cuPotential plugin for OpenMM, the OpenFF / GAFF generators, the test and lint tools)
# plus fmeta itself.
#
#   docker build -t fmeta:dev .            (scripts/in_docker.sh --build does this)
#   docker run --rm --gpus all --user "$(id -u):$(id -g)" -v "$PWD":/work fmeta:dev auto ...
#
# The base image is pinned by digest and the environment by the lock, so a rebuild gives the
# environment the GPU gates were recorded in. Change packages in environment.yml, NVIDIA's files
# in docker/nvidia.pins, and regenerate the lock with scripts/update_lock.sh.
#
# The image holds software of NVIDIA under NVIDIA's licences (the cuPotential plugin, the CUDA
# compatibility libraries and the MPS programs of their driver): the texts are in
# /opt/fmeta/licenses.
# The optional structure image has its own PyTorch and NumPy environment.
# Resolve its lock separately, without installing CUDA wheels or loading a model.
FROM python:3.11-slim-bookworm@sha256:239247b4474bd06f64928957080b8b3f0e6b889288c1d1c9cbe77ad489628254 AS boltz-tools
RUN pip install --no-cache-dir uv==0.8.22

FROM boltz-tools AS boltz-resolve
COPY docker/boltz.in /tmp/boltz.in
RUN uv pip compile --python-platform x86_64-unknown-linux-gnu --generate-hashes \
    --output-file /tmp/boltz.lock /tmp/boltz.in

FROM scratch AS boltz-lock
COPY --from=boltz-resolve /tmp/boltz.lock /boltz.lock

# This target is independent of the large MD environment. The interpreter lives
# with its packages, so neither NumPy 1.x nor CUDA PyTorch enters OpenMM's PATH.
FROM boltz-tools AS boltz-runtime
COPY docker/boltz.lock /tmp/boltz.lock
ENV UV_PYTHON_INSTALL_DIR=/opt/boltz-python
RUN uv python install 3.11.13 && uv venv --managed-python --python 3.11.13 /opt/boltz \
    && uv pip install --no-cache --python /opt/boltz/bin/python --require-hashes -r /tmp/boltz.lock \
    && /opt/boltz/bin/boltz --help

FROM mambaorg/micromamba:2.10.0-ubuntu24.04@sha256:c3897a06f87c1c13f038188b3665a8c4162da62eac5109ae6a939d1e290dcefa AS md

LABEL org.opencontainers.image.source="https://github.com/ytworks/fmeta" \
      org.opencontainers.image.description="fmeta: funnel metadynamics on OpenMM (GPU)"

# The copy of the lock inside the image is how a process tells that it runs in the official
# environment (scripts/gpu_gates.py records evidence only when it matches the repository's lock).
COPY --chown=$MAMBA_USER:$MAMBA_USER conda-linux-64.lock /opt/fmeta/conda-linux-64.lock
RUN micromamba install -y -n base -f /opt/fmeta/conda-linux-64.lock \
    && micromamba clean --all --yes --force-pkgs-dirs

USER root
# OpenCL finds the NVIDIA driver through this file; the driver library itself is mounted by
# the NVIDIA container runtime. /work is where a run directory or the repository is mounted.
RUN mkdir -p /etc/OpenCL/vendors \
    && echo "libnvidia-opencl.so.1" > /etc/OpenCL/vendors/nvidia.icd \
    && mkdir -p /work && chmod 1777 /work
# The CUDA compatibility libraries and the MPS programs of their driver (the files and their
# sha256 sums are named in the lock) and the licence texts of NVIDIA's software.
RUN --mount=type=bind,source=docker/install_nvidia.sh,target=/tmp/install_nvidia.sh \
    bash /tmp/install_nvidia.sh
COPY --chmod=755 docker/entrypoint.sh /usr/local/bin/fmeta-entry
USER $MAMBA_USER

COPY --chown=$MAMBA_USER:$MAMBA_USER pyproject.toml README.md /opt/fmeta/source/
COPY --chown=$MAMBA_USER:$MAMBA_USER src /opt/fmeta/source/src
ARG MAMBA_DOCKERFILE_ACTIVATE=1
RUN python -m pip install --no-deps --no-build-isolation --no-cache-dir /opt/fmeta/source

ARG LOCK_SHA256=""
LABEL fmeta.lock.sha256="$LOCK_SHA256"

# GPU numbers inside the container follow nvidia-smi (CUDA would otherwise order by speed).
ENV NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    CUDA_DEVICE_ORDER=PCI_BUS_ID
WORKDIR /work
# tini is the init process: it forwards the signals of `docker stop` and reaps children.
ENTRYPOINT ["/opt/conda/bin/tini", "--", "/usr/local/bin/fmeta-entry", "fmeta"]
CMD ["--help"]

FROM md AS structures
COPY --from=boltz-runtime /opt/boltz-python /opt/boltz-python
COPY --from=boltz-runtime /opt/boltz /opt/boltz
COPY docker/boltz.lock /opt/fmeta/boltz.lock
ARG BOLTZ_SHA256
LABEL fmeta.boltz.sha256="$BOLTZ_SHA256"
ENV BOLTZ_CACHE=/opt/boltz-cache
# Triton builds its CUDA driver extension at first use. Keep the compiler and
# C headers in the inference target only. Python.h comes from boltz-python.
USER root
RUN apt-get update && apt-get install -y --no-install-recommends gcc libc6-dev \
    && rm -rf /var/lib/apt/lists/*
USER $MAMBA_USER
RUN --mount=type=bind,source=docker/check_boltz.py,target=/tmp/check_boltz.py \
    /opt/boltz/bin/python /tmp/check_boltz.py
RUN /opt/boltz/bin/boltz --help

# Keep ordinary MD builds small, including the legacy CI and publish workflows.
FROM md AS default
