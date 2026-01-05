# # Use a base Ubuntu image
# FROM ubuntu:22.04

# # Avoid interactive prompts
# ENV DEBIAN_FRONTEND=noninteractive

# # Install system dependencies including ffmpeg
# RUN apt-get update && apt-get install -y \
#     curl git python3 python3-pip python3-venv build-essential ffmpeg \
#     && rm -rf /var/lib/apt/lists/*

# # Install Ollama
# RUN curl -fsSL https://ollama.com/install.sh | sh

# # Add Ollama to PATH
# ENV PATH="/root/.ollama/bin:$PATH"

# # Set work directory
# WORKDIR /app

# # Copy requirements and install
# COPY requirements.txt .
# RUN pip install --no-cache-dir -r requirements.txt

# # Copy entire app code
# COPY . .

# # Expose FastAPI default port
# EXPOSE 80

# # Run Ollama server in background & start FastAPI app
# CMD ollama serve & uvicorn main:app --host :: --port 80
# CUDA + cuDNN + Ubuntu base
FROM nvidia/cuda:12.3.2-cudnn9-runtime-ubuntu22.04

# Avoid interactive prompts
ENV DEBIAN_FRONTEND=noninteractive

# Install dependencies
RUN apt-get update && apt-get install -y \
    curl git python3 python3-pip python3-venv build-essential ffmpeg wget file \
    && rm -rf /var/lib/apt/lists/*

# Install Ollama
RUN curl -fsSL https://ollama.com/install.sh | sh
ENV PATH="/root/.ollama/bin:$PATH"

# Set workdir
WORKDIR /app

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy app code
COPY . .

# Expose FastAPI port
EXPOSE 80

# Start server (Ollama + FastAPI)
CMD ollama serve & uvicorn voice:app --host :: --port 80
