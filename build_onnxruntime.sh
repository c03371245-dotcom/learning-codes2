#!/bin/bash
set -e

ONNX_VERSION="v1.19.2"
SDK_DIR="$HOME/onnxruntime_cpp"
mkdir -p $SDK_DIR
cd $SDK_DIR

if [ ! -f "onnxruntime-linux-x64-${ONNX_VERSION}.tgz" ]; then
    wget https://github.com/microsoft/onnxruntime/releases/download/${ONNX_VERSION}/onnxruntime-linux-x64-${ONNX_VERSION}.tgz
fi

tar -xzf onnxruntime-linux-x64-${ONNX_VERSION}.tgz --strip-components=1

cd ~/projects/summerwork/cpp
mkdir -p build
cd build
cmake .. -DONNXRUNTIME_DIR=$SDK_DIR
make

echo "✅ 编译完成，执行 ./yolov5_cpp 即可推理 ONNX 模型"
