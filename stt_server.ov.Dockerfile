# stt_server on OpenVINO (STT_ENGINE=openvino, ov_whisper.py): for a machine without an NVIDIA card - an Intel GPU (the
# Arc of Core Ultra laptops, STT_OV_DEVICE=GPU) or a CPU-only server (STT_OV_DEVICE=CPU). Image stt_server:1.0-ov.
# The NVIDIA machines keep stt_server.Dockerfile (stt_server:1.0, PyTorch on CUDA): nothing of this reaches them.
#   docker build -f stt_server.ov.Dockerfile -t stt_server:1.0-ov .
# Its model: Intel's converted Whisper in data/models/whisper-large-v3-turbo-int8-ov (README "OpenVINO").
# Under WSL the GPU needs /dev/dxg and /usr/lib/wsl in the container (cortex/deploy/gpu/intel.yml); none for the CPU.
# Ubuntu, not the Debian base of stt_server-server: Intel's GPU runtime comes from the archive the embeddings server's
# Arc image and llama.cpp's Intel image use, and OpenVINO GenAI 2026.5 has no Python 3.10 build. PyTorch is the CPU
# build - here it only runs Silero VAD - at the version of base-requirements.lock, as the other packages; torch and
# torchaudio named again in the second install, or silero-vad's unpinned torchaudio brought the CUDA build (10.2 GB)
FROM ubuntu:24.04
ENV DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
RUN apt-get update && apt-get install -y --no-install-recommends software-properties-common gpg-agent ca-certificates \
 && add-apt-repository -y ppa:kobuk-team/intel-graphics \
 && apt-get update && apt-get install -y --no-install-recommends libze1 libze-intel-gpu1 intel-opencl-icd \
      python3 python3-venv \
 && apt-get purge -y software-properties-common gpg-agent && apt-get autoremove -y && rm -rf /var/lib/apt/lists/*
RUN python3 -m venv /venv \
 && /venv/bin/pip install --no-cache-dir torch==2.8.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cpu \
 && /venv/bin/pip install --no-cache-dir transformers==4.57.0 tokenizers==0.22.1 safetensors==0.6.2 numpy==2.2.6 \
      silero-vad==6.0.0 onnxruntime==1.23.1 python-socketio==5.14.1 python-engineio==4.12.3 uvicorn==0.37.0 \
      openvino-genai==2026.5.0.0 torch==2.8.0 torchaudio==2.8.0
# Nano (STT_MODEL=nano, nano_cpp.py) on the CPU: transcribe.cpp's PyPI wheel with its own CPU library (one per
# processor generation, the best loaded at start). Its Vulkan module finds no libvulkan here and stays unloaded: under
# WSL the Arc is reached only through Mesa's experimental dzn driver, measured no faster than the CPU (2026-12-08)
RUN /venv/bin/pip install --no-cache-dir transcribe-cpp==0.6.0 transcribe-cpp-native==0.6.0
ENV PATH=/venv/bin:$PATH STT_ENGINE=openvino
WORKDIR /stt_server
COPY stt_server.py ov_whisper.py nano_cpp.py /stt_server/
EXPOSE 2700
CMD ["python", "-u", "stt_server.py"]
