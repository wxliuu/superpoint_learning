#pragma once
#include <onnxruntime/onnxruntime_cxx_api.h>
#include <opencv2/opencv.hpp>
#include <string>
#include <vector>

class DescOnlyOnnxRunner {
public:
    DescOnlyOnnxRunner(const std::string& model_path,
                       bool use_cuda = false,
                       bool align_corners = false,
                       bool do_post_norm = true);

    // gray: CV_32F, single channel, [0,1]; pts: pixel coords
    // desc_out: CV_32F, shape 256 x M (columns are descriptors)
    void run(const cv::Mat& gray,
             const std::vector<cv::Point2f>& pts,
             cv::Mat& desc_out);

private:
    void initSession(bool use_cuda);

    Ort::Env env_{ORT_LOGGING_LEVEL_WARNING, "desc_runner"};
    Ort::Session session_{nullptr};
    Ort::SessionOptions session_options_;
    Ort::MemoryInfo mem_info_{Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)};
    std::vector<const char*> input_names_;
    std::vector<const char*> output_names_;
    std::string model_path_;
    bool align_corners_ = false;
    bool do_post_norm_ = true;
};
