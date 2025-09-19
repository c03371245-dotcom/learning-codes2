#include <onnxruntime_cxx_api.h>
#include <opencv2/opencv.hpp>
#include <iostream>
#include <vector>

using namespace cv;
using namespace std;

// 将图像转换为模型输入
void preprocess(const Mat& img, std::vector<float>& input_tensor_values, int input_width, int input_height) {
    Mat resized;
    cv::resize(img, resized, Size(input_width, input_height));
    resized.convertTo(resized, CV_32F, 1.0 / 255);

    // HWC -> CHW
    for (int c = 0; c < 3; c++) {
        for (int i = 0; i < input_height; i++) {
            for (int j = 0; j < input_width; j++) {
                input_tensor_values[c * input_width * input_height + i * input_width + j] = resized.at<Vec3f>(i, j)[c];
            }
        }
    }
}

int main() {
    string model_path = "../models/yolov5s.onnx";
    string image_path = "../images/test.jpg";

    Mat img = imread(image_path);
    if (img.empty()) {
        cerr << "Failed to read image: " << image_path << endl;
        return -1;
    }

    int input_width = 640;
    int input_height = 640;

    std::vector<float> input_tensor_values(3 * input_width * input_height);

    preprocess(img, input_tensor_values, input_width, input_height);

    Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "YOLOv5");
    Ort::SessionOptions session_options;
    session_options.SetIntraOpNumThreads(1);
    session_options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_BASIC);

    Ort::Session session(env, model_path.c_str(), session_options);

    Ort::AllocatorWithDefaultOptions allocator;

    // 获取输入信息
    auto input_name = session.GetInputName(0, allocator);
    std::vector<int64_t> input_node_dims = {1, 3, input_height, input_width};

    Ort::MemoryInfo memory_info = Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeCPU);
    Ort::Value input_tensor = Ort::Value::CreateTensor<float>(memory_info, input_tensor_values.data(), input_tensor_values.size(), input_node_dims.data(), input_node_dims.size());

    // 推理
    auto output_tensors = session.Run(Ort::RunOptions{nullptr}, &input_name, &input_tensor, 1, session.GetOutputNames(allocator), session.GetOutputCount());

    float* output = output_tensors[0].GetTensorMutableData<float>();

    // 输出的维度: [1, num_boxes, 85] (x,y,w,h,conf,80 classes)
    int num_boxes = 25200;  // yolov5s 640x640 输出
    int num_classes = 80;

    // 简单筛选高置信度框
    for (int i = 0; i < num_boxes; i++) {
        float conf = output[i * (num_classes + 5) + 4];
        if (conf > 0.5) {  // 阈值
            float cx = output[i * (num_classes + 5) + 0] * img.cols / input_width;
            float cy = output[i * (num_classes + 5) + 1] * img.rows / input_height;
            float w  = output[i * (num_classes + 5) + 2] * img.cols / input_width;
            float h  = output[i * (num_classes + 5) + 3] * img.rows / input_height;

            int x1 = int(cx - w / 2);
            int y1 = int(cy - h / 2);
            int x2 = int(cx + w / 2);
            int y2 = int(cy + h / 2);

            rectangle(img, Point(x1, y1), Point(x2, y2), Scalar(0, 0, 255), 2);
        }
    }

    imwrite("../images/result.jpg", img);
    cout << "Result saved to ../images/result.jpg" << endl;

    return 0;
}
