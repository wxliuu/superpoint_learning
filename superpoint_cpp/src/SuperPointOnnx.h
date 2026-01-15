#pragma once
#include <onnxruntime/onnxruntime_cxx_api.h>
#include <opencv2/opencv.hpp>
#include <vector>
#include <string>
#include <thread>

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
                   int max_kpts = 0);

    Result run(const cv::Mat& gray); // gray float32 [0,1], single channel

    int cell_size() const { return cell_; }
    int border_remove() const { return border_remove_; }
    float conf_thresh() const { return conf_thresh_; }
    float nn_thresh() const { return nn_thresh_; }

private:
    Result process(const cv::Mat& gray);
    void ensureBuffers();
    std::vector<int> nmsCoarse(const std::vector<cv::Point2f>& pts,
                               const std::vector<float>& confs);
    void sampleDescriptors(const float* coarse_desc,
                           const std::vector<cv::Point2f>& pts,
                           cv::Mat& out_desc) const;

    Ort::Env env_{ORT_LOGGING_LEVEL_WARNING, "superpoint"};
    Ort::Session session_{nullptr};
    Ort::SessionOptions session_options_;
    Ort::MemoryInfo memory_info_{Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)};
    Ort::RunOptions run_options_{nullptr};
    Ort::IoBinding binding_{nullptr};

    std::vector<float> input_buf_;
    std::vector<float> heatmap_buf_;
    std::vector<float> desc_buf_;
    Ort::Value input_val_{nullptr};
    Ort::Value heatmap_val_{nullptr};
    Ort::Value desc_val_{nullptr};
    cv::Mat heatmap_mat_;
    cv::Mat1b grid_coarse_;
    std::vector<cv::Point2f> pts_buf_;
    std::vector<float> confs_buf_;

    std::vector<const char*> input_names_;
    std::vector<const char*> output_names_;

    const int H_ = 480;
    const int W_ = 640;
    const int cell_ = 8;
    const int Hc_ = H_ / cell_;
    const int Wc_ = W_ / cell_;
    const int border_remove_ = 4;

    int nms_dist_;
    float conf_thresh_;
    float nn_thresh_;
    int max_kpts_;
};
