# Unified SuperFastTree Docker image (Linux x86_64: CPU by default, -gpu enables CUDA 12)
#
# Unified CPU + CUDA build (default; runs on both CPU-only and NVIDIA GPU hosts):
#   docker build -t superfasttree:latest .
#
# Pure-CPU build without CUDA Toolkit:
#   docker build --build-arg BASE_IMAGE=ubuntu:22.04 \
#                --build-arg CMAKE_ARGS="-DPORTABLE=ON -DUSE_CUDA=OFF -DBUILD_TESTING=OFF" \
#                -t superfasttree:cpu .

ARG BASE_IMAGE=nvidia/cuda:12.8.1-devel-ubuntu22.04
ARG RUNTIME_IMAGE=ubuntu:22.04

FROM ${BASE_IMAGE} AS builder

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        cmake \
        ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /src
COPY . .

ARG CMAKE_ARGS="-DPORTABLE=ON -DUSE_CUDA=ON -DCUDA_ARCH=70;75;80;86;89;90;100;120 -DBUILD_TESTING=OFF"
RUN cmake -B build ${CMAKE_ARGS} \
    && cmake --build build -j"$(nproc)" \
    && cmake --install build --prefix /usr/local

FROM ${RUNTIME_IMAGE}

ENV DEBIAN_FRONTEND=noninteractive \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgomp1 \
        libstdc++6 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /usr/local/bin/superfasttree /usr/local/bin/superfasttree
COPY --from=builder /usr/local/share/man/man1/superfasttree.1 /usr/local/share/man/man1/superfasttree.1

ENTRYPOINT ["superfasttree"]
CMD ["-h"]
