# superFastTree Docker image (Linux x86_64)
#
# Portable CPU build (default):
#   docker build -t superfasttree:latest .
#
# Unified CPU + CUDA build:
#   docker build --build-arg BASE_IMAGE=nvidia/cuda:12.6.3-devel-ubuntu22.04 \
#                --build-arg RUNTIME_IMAGE=nvidia/cuda:12.6.3-runtime-ubuntu22.04 \
#                --build-arg CMAKE_ARGS="-DPORTABLE=ON -DUSE_CUDA=ON" \
#                -t superfasttree:cuda .

ARG BASE_IMAGE=ubuntu:22.04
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

ARG CMAKE_ARGS="-DPORTABLE=ON"
RUN cmake -B build ${CMAKE_ARGS} \
    && cmake --build build -j"$(nproc)" \
    && cmake --install build --prefix /usr/local

FROM ${RUNTIME_IMAGE}

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgomp1 \
        libstdc++6 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /usr/local/bin/superFastTree /usr/local/bin/superFastTree
COPY --from=builder /usr/local/share/man/man1/superFastTree.1 /usr/local/share/man/man1/superFastTree.1

ENTRYPOINT ["superFastTree"]
CMD ["-h"]
