FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends git libgl1 libxrender1 libxext6 libsm6 libglu1-mesa xvfb xauth tk && rm -rf /var/lib/apt/lists/*
COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt
