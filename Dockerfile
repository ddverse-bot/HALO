# CPU image. For GPU, start from a CUDA-enabled PyTorch base image instead (e.g. pytorch/pytorch:*-cuda*-runtime).
FROM python:3.11-slim
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /workspace
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .
# Datasets are NOT baked in: mount them at run time (see docker-compose.yml / README).
ENTRYPOINT ["python"]
CMD ["tests/test_components.py"]
