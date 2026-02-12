#pragma once

#include <onnxruntime/onnxruntime_cxx_api.h>
#include <opencv2/opencv.hpp>

#include <string>
#include <vector>

class LightGlueOnnx {
public:
    enum class KeypointNorm {
        kNone = 0,
        kZeroOne,
        kMinusOneOne
    };

    LightGlueOnnx(const std::string& model_path,
                  int max_kpts = 200,
                  bool use_gpu = true,
                  KeypointNorm norm = KeypointNorm::kMinusOneOne,
                  float score_thresh = 0.0f);

    bool match(const std::vector<cv::Point2f>& kpts0, const cv::Mat& desc0,
               const std::vector<cv::Point2f>& kpts1, const cv::Mat& desc1,
               const cv::Size& image0_size, const cv::Size& image1_size,
               std::vector<cv::DMatch>& matches, std::vector<float>& scores);

    bool use_gpu() const { return use_gpu_; }
    KeypointNorm norm_mode() const { return norm_mode_; }

private:
    void loadIoNames();
    void resolveIoNames();

    void packKeypoints(const std::vector<cv::Point2f>& kpts, int n,
                       int width, int height, std::vector<float>& out) const;
    void packDescriptors(const cv::Mat& desc, int n, std::vector<float>& out) const;

    Ort::Env env_{ORT_LOGGING_LEVEL_WARNING, "lightglue"};
    Ort::Session session_{nullptr};
    Ort::SessionOptions session_options_;
    Ort::MemoryInfo memory_info_{Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)};

    std::string model_path_;
    bool use_gpu_ = true;
    int max_kpts_ = 200;
    KeypointNorm norm_mode_ = KeypointNorm::kMinusOneOne;
    float score_thresh_ = 0.0f;

    std::vector<std::string> input_name_storage_;
    std::vector<std::string> output_name_storage_;
    std::vector<const char*> input_names_;
    std::vector<const char*> output_names_;

    std::string name_kpts0_;
    std::string name_kpts1_;
    std::string name_desc0_;
    std::string name_desc1_;
    std::string name_matches0_;
    std::string name_matches1_;
    std::string name_mscores0_;
    std::string name_mscores1_;

    // True if model provides matches1/mscores1 (used for mutual check).
    // If false (e.g. model outputs only 2 tensors), we fallback to one-way matching.
    bool has_reverse_outputs_ = true;

    // If true, output names are unknown/unstable (e.g. output_0/output_1). We bind all model outputs
    // and infer semantic roles (matches0/matches1/mscores0/mscores1) after Run() using dtype/shape/content.
    bool fallback_mode_ = false;
    std::vector<std::string> fallback_output_names_;

    std::vector<float> kpts0_buf_;
    std::vector<float> kpts1_buf_;
    std::vector<float> desc0_buf_;
    std::vector<float> desc1_buf_;
};
