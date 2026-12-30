FROM python:3.13-slim
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 libgomp1 && rm -rf /var/lib/apt/lists/*
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt && pip install --no-cache-dir torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cpu && pip install --no-cache-dir open-clip-torch transformers==4.57.6 ultralytics rapidocr-onnxruntime==1.2.3 onnxruntime
# Match the Windows runtime in scripts/download-local-models.ps1. CPU Linux x86-64 only.
ADD --checksum=sha256:5c821a3f102c46c41c00c496cfdff109356f075a1d83bc3178d181a261233433 https://github.com/ggml-org/llama.cpp/releases/download/b13578/llama-b13578-bin-ubuntu-x64.tar.gz /tmp/llama.tar.gz
ENV LD_LIBRARY_PATH=/opt/llama DS_LLAMA_DIR=/opt/llama
RUN mkdir /opt/llama && tar xzf /tmp/llama.tar.gz --strip-components=1 -C /opt/llama && rm /tmp/llama.tar.gz \
    && /opt/llama/llama-completion --version && /opt/llama/llama-mtmd-cli --help >/dev/null
COPY backend ./backend
COPY web ./web
RUN useradd --create-home appuser && mkdir data runs /app/keys && chown appuser data runs /app/keys && chmod 700 data /app/keys
USER appuser
CMD ["uvicorn","backend.wardrobe:app","--host","0.0.0.0","--port","8765","--no-access-log","--no-proxy-headers"]
