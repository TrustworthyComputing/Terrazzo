# Build and run environment, the toolchain the results were measured with: the CUDA 13.0.3 toolkit (nvcc 13.0.88) on
# Ubuntu 24.04, clang 18 with LLVM's OpenMP for the C++ code, the C++ dependencies, and Python 3.12 with the pinned
# packages that prepare the model data.
# Run it with the NVIDIA Container Toolkit and the repository mounted (artifact/README.md); ncu is part of the toolkit.
FROM nvidia/cuda:13.0.3-devel-ubuntu24.04@sha256:b7ae301dea2c162444795462ce17a05f6a516e5a75944b57af5b88540a1a2266

# Ubuntu packages exactly as the archive had them on 2026-11-30 (Ubuntu's snapshot service): the versions of the
# paper's machine, clang 18.1.3, CMake 3.28.3, GMP 6.3.0, OpenBLAS 0.3.26, nlohmann-json 3.11.3, Python 3.12.3.
ENV DEBIAN_FRONTEND=noninteractive
RUN sed -E -i 's#http://(archive|security)\.ubuntu\.com/ubuntu/?#https://snapshot.ubuntu.com/ubuntu/20261130T000000Z/#' \
      /etc/apt/sources.list.d/ubuntu.sources && grep -q snapshot.ubuntu.com /etc/apt/sources.list.d/ubuntu.sources && \
    apt-get update && apt-get -y install --no-install-recommends build-essential clang-18 libomp-18-dev cmake git \
      ca-certificates libgmp-dev libopenblas-dev nlohmann-json3-dev python3 python3-venv && \
    apt-get clean && rm -rf /var/lib/apt/lists/*

# The model-data packages (pinned in requirements.txt); bench/prepare_*.sh use this interpreter through PYTHON.
ENV CC=clang-18 CXX=clang++-18 VIRTUAL_ENV=/opt/venv PYTHON=/opt/venv/bin/python
COPY src/gl/ai/python/requirements.txt /opt/requirements.txt
RUN python3 -m venv $VIRTUAL_ENV && $VIRTUAL_ENV/bin/pip install --no-cache-dir -r /opt/requirements.txt

# The repository is mounted from the host, owned by another user than the container's root: let git read it.
RUN git config --system --add safe.directory '*'
