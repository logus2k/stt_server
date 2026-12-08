# stt_server on an NVIDIA machine (stt_server:1.0): PyTorch's Whisper, and Nano on transcribe.cpp (nano_cpp.py).
#   docker build -t stt_server:1.0 -f stt_server.Dockerfile .

# transcribe.cpp built with its CUDA backend: the published CUDA package (transcribe-cpp-native-cu12) is an empty
# placeholder at 0.6.0, so the library is built here, from the release the Python binding below is made for (the
# binding checks the library's layout when it loads). CUDA 12.8: the version of the NVIDIA libraries PyTorch brought
# into the base image (base-requirements.lock: nvidia-cuda-runtime-cu12 12.8.90, nvidia-cublas-cu12 12.8.4.1), which
# the library then uses - none is copied (cudart, cublas, and NCCL, which ggml's CUDA backend links when the build
# image has it: LD_LIBRARY_PATH below). The card's code is named, not "native": a build has no card to ask, and nvcc
# then compiles for its oldest target (measured 2026-12-08: sm_75 on a 4090) - Turing and Ampere as portable code,
# the RTX 3000 and 4000 series as their own.
FROM nvidia/cuda:12.8.1-devel-ubuntu24.04 AS nano
RUN apt-get update && apt-get install -y --no-install-recommends cmake git ca-certificates \
 && rm -rf /var/lib/apt/lists/*
RUN git clone --depth 1 --branch v0.6.0 https://github.com/handy-computer/transcribe.cpp /src
WORKDIR /src
RUN cmake -B build -DCMAKE_BUILD_TYPE=Release -DTRANSCRIBE_BUILD_SHARED=ON -DTRANSCRIBE_CUDA=ON \
      -DTRANSCRIBE_BUILD_TESTS=OFF -DTRANSCRIBE_BUILD_EXAMPLES=OFF \
      "-DCMAKE_CUDA_ARCHITECTURES=75-virtual;80-virtual;86-real;89-real" \
 && cmake --build build -j "$(nproc)" \
 && cmake --install build --prefix /opt/transcribe

FROM stt_server-server:1.0

USER root

# Nano's runtime: the Python binding (pure Python; its CPU library comes with it and is not the one used) and the
# library built above, which the binding loads from TRANSCRIBE_LIBRARY. Pinned here and not in the base image
# (base-requirements.lock): rebuilding the base reinstalls PyTorch. LD_LIBRARY_PATH names only NVIDIA's libraries:
# the built library finds its own beside it, and with its folder there the binding's CPU library - what nano_cpp.py
# loads in a container started without a card, where the CUDA build cannot load - would take the CUDA ggml too.
RUN pip install --no-cache-dir transcribe-cpp==0.6.0 transcribe-cpp-native==0.6.0
COPY --from=nano /opt/transcribe/lib /opt/transcribe/lib
ENV TRANSCRIBE_LIBRARY=/opt/transcribe/lib/libtranscribe.so \
    LD_LIBRARY_PATH=/usr/local/lib/python3.10/site-packages/nvidia/cuda_runtime/lib:/usr/local/lib/python3.10/site-packages/nvidia/cublas/lib:/usr/local/lib/python3.10/site-packages/nvidia/nccl/lib

COPY stt_server.py nano_cpp.py /stt_server/

EXPOSE 2700

WORKDIR /stt_server

CMD ["python", "-u", "stt_server.py"]
