#include "SuperPointOnnx.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <filesystem>

namespace fs = std::filesystem;

SuperPointOnnx::SuperPointOnnx(const std::string& model_path,
                               int nms_dist,
                               float conf_thresh,
                               float nn_thresh,
                               int max_kpts)
    : nms_dist_(nms_dist), conf_thresh_(conf_thresh), nn_thresh_(nn_thresh), max_kpts_(max_kpts) {
    session_options_.SetGraphOptimizationLevel(ORT_ENABLE_ALL);
    session_options_.SetIntraOpNumThreads(static_cast<int>(std::thread::hardware_concurrency()));
    session_ = Ort::Session(env_, model_path.c_str(), session_options_);
    binding_ = Ort::IoBinding(session_);
    run_options_ = Ort::RunOptions{nullptr};
    input_names_ = {"input"};
    output_names_ = {"heatmap", "desc"};
    ensureBuffers();
}

void SuperPointOnnx::ensureBuffers() {
    input_buf_.resize(static_cast<size_t>(H_ * W_));
    heatmap_buf_.resize(static_cast<size_t>(H_ * W_));
    desc_buf_.resize(static_cast<size_t>(256 * Hc_ * Wc_));
    heatmap_mat_ = cv::Mat(H_, W_, CV_32F, heatmap_buf_.data());
    grid_coarse_.create(Hc_, Wc_);

    const int64_t input_shape[4] = {1, 1, H_, W_};
    input_val_ = Ort::Value::CreateTensor<float>(
        memory_info_, input_buf_.data(), input_buf_.size(), input_shape, 4);

    const int64_t hm_shape[4] = {1, 1, H_, W_};
    heatmap_val_ = Ort::Value::CreateTensor<float>(
        memory_info_, heatmap_buf_.data(), heatmap_buf_.size(), hm_shape, 4);

    const int64_t desc_shape[4] = {1, 256, Hc_, Wc_};
    desc_val_ = Ort::Value::CreateTensor<float>(
        memory_info_, desc_buf_.data(), desc_buf_.size(), desc_shape, 4);
}

SuperPointOnnx::Result SuperPointOnnx::run(const cv::Mat& gray) {
    if (gray.empty()) {
        throw std::runtime_error("Input image is empty");
    }
    if (gray.channels() != 1) {
        throw std::runtime_error("Input image must be single-channel grayscale");
    }
    if (gray.type() != CV_32F) {
        throw std::runtime_error("Input image must be CV_32F in [0,1]");
    }
    if (gray.rows != H_ || gray.cols != W_) {
        throw std::runtime_error("Input image must be 480x640 to match fixed ONNX model");
    }
    if (!gray.isContinuous()) {
        return process(gray.clone());
    }
    return process(gray);
}

SuperPointOnnx::Result SuperPointOnnx::process(const cv::Mat& gray) {
    // copy image data into persistent buffer (ensures contiguous)
    std::memcpy(input_buf_.data(), gray.ptr<float>(), input_buf_.size() * sizeof(float));

    binding_.ClearBoundInputs();
    binding_.ClearBoundOutputs();
    binding_.BindInput(input_names_[0], input_val_);
    binding_.BindOutput(output_names_[0], heatmap_val_);
    binding_.BindOutput(output_names_[1], desc_val_);

    session_.Run(run_options_, binding_);

    // collect points above threshold
    pts_buf_.clear();
    confs_buf_.clear();
    pts_buf_.reserve(2000);
    confs_buf_.reserve(pts_buf_.capacity());

    for (int y = 0; y < H_; ++y) {
        const float* row = heatmap_mat_.ptr<float>(y);
        for (int x = 0; x < W_; ++x) {
            float p = row[x];
            if (p >= conf_thresh_) {
                pts_buf_.emplace_back(static_cast<float>(x), static_cast<float>(y));
                confs_buf_.push_back(p);
            }
        }
    }

    std::vector<int> keep = nmsCoarse(pts_buf_, confs_buf_);

    std::vector<cv::Point2f> pts_nms;
    std::vector<float> confs_nms;
    pts_nms.reserve(keep.size());
    confs_nms.reserve(keep.size());
    for (int idx : keep) {
        const cv::Point2f& p = pts_buf_[idx];
        if (p.x < border_remove_ || p.x >= (W_ - border_remove_) ||
            p.y < border_remove_ || p.y >= (H_ - border_remove_)) {
            continue;
        }
        pts_nms.push_back(p);
        confs_nms.push_back(confs_buf_[idx]);
        if (max_kpts_ > 0 && static_cast<int>(pts_nms.size()) >= max_kpts_) break;
    }

    Result res;
    res.points = std::move(pts_nms);
    res.scores = std::move(confs_nms);
    sampleDescriptors(desc_buf_.data(), res.points, res.descriptors);
    res.heatmap = heatmap_mat_;
    return res;
}

std::vector<int> SuperPointOnnx::nmsCoarse(const std::vector<cv::Point2f>& pts,
                                           const std::vector<float>& confs) {
    std::vector<int> keep;
    const int N = static_cast<int>(pts.size());
    if (N == 0) return keep;

    std::vector<int> order(N);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int a, int b) { return confs[a] > confs[b]; });

    grid_coarse_.setTo(0);
    const int pad = std::max(1, (nms_dist_ + cell_ - 1) / cell_);

    for (int idx : order) {
        int cx = static_cast<int>(std::round(pts[idx].x / static_cast<float>(cell_)));
        int cy = static_cast<int>(std::round(pts[idx].y / static_cast<float>(cell_)));
        if (cx < 0 || cx >= Wc_ || cy < 0 || cy >= Hc_) continue;
        if (grid_coarse_(cy, cx)) continue;
        keep.push_back(idx);
        int y0 = std::max(0, cy - pad);
        int y1 = std::min(Hc_ - 1, cy + pad);
        int x0 = std::max(0, cx - pad);
        int x1 = std::min(Wc_ - 1, cx + pad);
        for (int y = y0; y <= y1; ++y) {
            uchar* row = grid_coarse_.ptr<uchar>(y);
            std::fill(row + x0, row + x1 + 1, static_cast<uchar>(1));
        }
    }
    return keep;
}

void SuperPointOnnx::sampleDescriptors(const float* coarse_desc,
                                       const std::vector<cv::Point2f>& pts,
                                       cv::Mat& out_desc) const {
    const int D = 256;
    out_desc.create(D, static_cast<int>(pts.size()), CV_32F);
    if (pts.empty()) return;

    const float scale_x = (Wc_ - 1.f) / static_cast<float>(W_);
    const float scale_y = (Hc_ - 1.f) / static_cast<float>(H_);

    const int stride = out_desc.step1();
    float* data = out_desc.ptr<float>();

    std::vector<int> x0v(pts.size()), x1v(pts.size()), y0v(pts.size()), y1v(pts.size());
    std::vector<float> dxv(pts.size()), dyv(pts.size());
    for (size_t i = 0; i < pts.size(); ++i) {
        float x = pts[i].x * scale_x;
        float y = pts[i].y * scale_y;
        int x0 = static_cast<int>(std::floor(x));
        int y0 = static_cast<int>(std::floor(y));
        x0v[i] = x0;
        y0v[i] = y0;
        x1v[i] = std::min(x0 + 1, Wc_ - 1);
        y1v[i] = std::min(y0 + 1, Hc_ - 1);
        dxv[i] = x - x0;
        dyv[i] = y - y0;
    }

    for (size_t i = 0; i < pts.size(); ++i) {
        float dx = dxv[i];
        float dy = dyv[i];
        float w00 = (1 - dx) * (1 - dy);
        float w01 = (1 - dx) * dy;
        float w10 = dx * (1 - dy);
        float w11 = dx * dy;

        float norm = 0.f;
        const int x0 = x0v[i], x1 = x1v[i], y0 = y0v[i], y1 = y1v[i];
        for (int d = 0; d < D; ++d) {
            const float* base = coarse_desc + d * Hc_ * Wc_;
            float v00 = base[y0 * Wc_ + x0];
            float v01 = base[y1 * Wc_ + x0];
            float v10 = base[y0 * Wc_ + x1];
            float v11 = base[y1 * Wc_ + x1];
            float val = w00 * v00 + w01 * v01 + w10 * v10 + w11 * v11;
            data[d * stride + static_cast<int>(i)] = val;
            norm += val * val;
        }
        norm = std::sqrt(std::max(norm, 1e-12f));
        for (int d = 0; d < D; ++d) {
            data[d * stride + static_cast<int>(i)] /= norm;
        }
    }
}
