# <ADD THE REQUIRED CANARY COMMENT LINE FROM THE CI LOGS ABOVE THIS LINE>

FROM python:3.11-slim

WORKDIR /workspace

RUN apt-get update \    && apt-get install -y --no-install-recommends \       libglib2.0-0 libsm6 libxext6 libxrender1 \    && rm -rf /var/lib/apt/lists/*

COPY . /workspace

RUN pip install --no-cache-dir torch==2.2.0 numpy==1.26.4 matplotlib==3.8.2

CMD ["bash", "solution.sh"]
