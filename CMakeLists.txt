cmake_minimum_required(VERSION 3.10)
project(yolov5_cpp)

set(CMAKE_CXX_STANDARD 17)

# OpenCV
find_package(OpenCV REQUIRED)
include_directories(${OpenCV_INCLUDE_DIRS})

# ONNX Runtime
set(ONNXRUNTIME_DIR "$ENV{HOME}/onnxruntime_cpp")  # 你的 ONNX Runtime SDK 安装路径
include_directories(${ONNXRUNTIME_DIR}/include)
link_directories(${ONNXRUNTIME_DIR}/lib)

add_executable(yolov5_cpp main.cpp)
target_link_libraries(yolov5_cpp ${OpenCV_LIBS} onnxruntime)
