#include <TRTInference/InferenceEngine.h>

#include <iostream>
#include <string>

int main(int argc, char** argv) {
    if (argc < 2 || argc > 3 || (argc == 3 && std::string(argv[2]) != "--fp32")) {
        std::cerr << "Usage: sonic_model_check MODEL.onnx [--fp32]\n";
        return 2;
    }
    Options options;
    const bool fp32 = argc == 3;
    options.precision = fp32 ? Precision::FP32 : Precision::FP16;
    std::string engine_path;
    if (!ConvertONNXToTRT(options, argv[1], engine_path, fp32 ? "check_fp32_" : "check_fp16_", false)) {
        std::cerr << "TensorRT conversion failed\n";
        return 1;
    }
    TRTInferenceEngine engine;
    if (!engine.Initialize(engine_path, 0) || !engine.InitInputs()) {
        std::cerr << "TensorRT engine initialization failed\n";
        return 1;
    }
    std::cout << "Engine: " << engine_path << '\n';
    for (const auto& name : engine.GetInputTensorNames()) {
        std::cout << "Input: " << name << '\n';
    }
    for (const auto& name : engine.GetOutputTensorNames()) {
        std::cout << "Output: " << name << '\n';
    }
}
