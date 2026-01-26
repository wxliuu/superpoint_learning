#pragma once
#include <onnxruntime/onnxruntime_cxx_api.h>
#include <opencv2/opencv.hpp>
#include <vector>
#include <string>

class SuperPointOnnx {
public:
    struct Result {
        std::vector<cv::Point2f> points;  // (x, y)
        std::vector<float> scores;        // confidence per point
        cv::Mat descriptors;              // 256 x N, CV_32F
        cv::Mat heatmap;                  // H x W, CV_32F
    };

    SuperPointOnnx(const std::string& model_path,
                   int nms_dist = 4,
                   float conf_thresh = 0.015f,
                   float nn_thresh = 0.7f,
                   int max_kpts = 0,
                   bool use_gpu = false,
                   bool descriptors_only = false);

    Result run(const cv::Mat& gray); // gray float32 [0,1], single channel

    int cell_size() const { return cell_; }
    int border_remove() const { return border_remove_; }
    float conf_thresh() const { return conf_thresh_; }
    float nn_thresh() const { return nn_thresh_; }
    void extractDescriptors(const cv::Mat& gray,
                               const std::vector<cv::Point2f>& pts,
                               cv::Mat& out_desc);
    // Convenience wrapper returning descriptors directly.
    cv::Mat extractDescriptors(const cv::Mat& gray,
                               const std::vector<cv::Point2f>& pts);

private:
    Result process(const cv::Mat& gray);
    std::vector<int> nmsFast(const std::vector<cv::Point2f>& pts,
                             const std::vector<float>& confs,
                             int H, int W) const;
    void sampleDescriptors(const float* coarse_desc, int Hc, int Wc,
                           const std::vector<cv::Point2f>& pts,
                           int H, int W, cv::Mat& out_desc) const;

    Ort::Env env_{ORT_LOGGING_LEVEL_WARNING, "superpoint"};
    Ort::Session session_{nullptr};
    Ort::SessionOptions session_options_;
    Ort::MemoryInfo memory_info_{Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)};
    std::vector<const char*> input_names_;
    std::vector<const char*> output_names_full_;
    std::vector<const char*> output_names_desc_only_;
    int nms_dist_;
    float conf_thresh_;
    float nn_thresh_;
    int max_kpts_;
    bool use_gpu_ = false;
    bool descriptors_only_ = false;
    std::string model_path_;
    const int cell_ = 8;
    const int border_remove_ = 4;
};
