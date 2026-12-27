# Inference engine image ("remote" topology). Build from the repo root:
#   docker build -f engine/Dockerfile -t reelserve-engine .
FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir numpy onnxruntime grpcio grpcio-tools protobuf
COPY proto proto
COPY ml/model.py ml/model.py
COPY engine/runtime.py engine/server.py engine/
RUN mkdir -p engine/gen && python -m grpc_tools.protoc -I proto --python_out=engine/gen --grpc_python_out=engine/gen proto/grpc_predict_v2.proto
EXPOSE 8001
ENTRYPOINT ["python", "engine/server.py", "--artifacts", "/artifacts", "--port", "8001"]
CMD ["--instances", "4", "--chunk", "8000"]
