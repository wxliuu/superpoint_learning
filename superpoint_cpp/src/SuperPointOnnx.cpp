#include "SuperPointOnnx.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <iostream>
#include <stdexcept>
#include <filesystem>

namespace fs = std::filesystem;

SuperPointOnnx::SuperPointOnnx(const std::string& model_path,
                               int nms_dist,
                               float conf_thresh,
                               float nn_thresh,
                               int max_kpts,
                               bool use_gpu,
                               bool descriptors_only)
    : nms_dist_(nms_dist),
      conf_thresh_(conf_thresh),
      nn_thresh_(nn_thresh),
      max_kpts_(max_kpts),
      use_gpu_(use_gpu),
      descriptors_only_(descriptors_only),
      model_path_(model_path) {
    session_options_.SetGraphOptimizationLevel(ORT_ENABLE_ALL);
    session_options_.SetIntraOpNumThreads(0);
    if (use_gpu_) {
        try {
            OrtCUDAProviderOptions cuda_opts{};
            cuda_opts.device_id = 0;
            cuda_opts.cudnn_conv_algo_search = OrtCudnnConvAlgoSearchExhaustive;
            cuda_opts.arena_extend_strategy = 1; // kNextPowerOfTwo
            cuda_opts.gpu_mem_limit = std::numeric_limits<size_t>::max();
            cuda_opts.do_copy_in_default_stream = 1;
            session_options_.AppendExecutionProvider_CUDA(cuda_opts);
        } catch (const Ort::Exception& e) {
            std::cerr << "[SuperPointOnnx] CUDA EP init failed, fallback to CPU: "
                      << e.what() << std::endl;
            use_gpu_ = false;
        }
    }
    try {
        session_ = Ort::Session(env_, model_path.c_str(), session_options_);
    } catch (const Ort::Exception& e) {
        if (use_gpu_) {
            std::cerr << "[SuperPointOnnx] CUDA session creation failed, fallback to CPU: "
                      << e.what() << std::endl;
            use_gpu_ = false;
            Ort::SessionOptions cpu_options;
            cpu_options.SetGraphOptimizationLevel(ORT_ENABLE_ALL);
            cpu_options.SetIntraOpNumThreads(0);
            session_ = Ort::Session(env_, model_path_.c_str(), cpu_options);
        } else {
            throw;
        }
    }
    // Names are fixed in our export script.
    input_names_ = {"input"};
    output_names_full_ = {"semi", "desc"};
    output_names_desc_only_ = {"desc"};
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
    if (!gray.isContinuous()) {
        return process(gray.clone());
    }
    return process(gray);
}

void SuperPointOnnx::extractDescriptors(const cv::Mat& gray,
                                        const std::vector<cv::Point2f>& pts,
                                        cv::Mat& out_desc) {
    const int H = gray.rows;
    const int W = gray.cols;
    const int64_t input_shape[4] = {1, 1, H, W};
    size_t input_size = static_cast<size_t>(H) * static_cast<size_t>(W);

    // Create tensor view on image data (no extra copy).
    Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
        memory_info_, const_cast<float*>(gray.ptr<float>()), input_size,
        input_shape, 4);

    std::vector<Ort::Value> output_tensors;
    try {
        output_tensors = session_.Run(Ort::RunOptions{nullptr},
                                      input_names_.data(), &input_tensor, 1,
                                      (descriptors_only_ ? output_names_desc_only_.data() : output_names_full_.data()),
                                      (descriptors_only_ ? output_names_desc_only_.size() : output_names_full_.size()));
    } catch (const Ort::Exception& e) {
        if (use_gpu_) {
            std::cerr << "[SuperPointOnnx] CUDA run failed, fallback to CPU: "
                      << e.what() << std::endl;
            // Re-create session without CUDA EP
            use_gpu_ = false;
            Ort::SessionOptions cpu_options;
            cpu_options.SetGraphOptimizationLevel(ORT_ENABLE_ALL);
            cpu_options.SetIntraOpNumThreads(0);
            session_ = Ort::Session(env_, model_path_.c_str(), cpu_options);
            output_tensors = session_.Run(Ort::RunOptions{nullptr},
                                          input_names_.data(), &input_tensor, 1,
                                          (descriptors_only_ ? output_names_desc_only_.data() : output_names_full_.data()),
                                          (descriptors_only_ ? output_names_desc_only_.size() : output_names_full_.size()));
        } else {
            throw;
        }
    }

    // desc: [1, 256, Hc, Wc]
    const Ort::Value& desc_tensor = descriptors_only_ ? output_tensors[0] : output_tensors[1];
    const float* coarse_desc = desc_tensor.GetTensorData<float>();
    auto desc_shape = desc_tensor.GetTensorTypeAndShapeInfo().GetShape();
    int Hc = static_cast<int>(desc_shape[2]);
    int Wc = static_cast<int>(desc_shape[3]);
    // std::cout << "[SuperPointOnnx] extractDescriptors: Hc=" << Hc << " Wc=" << Wc << std::endl;

    sampleDescriptors(coarse_desc, Hc, Wc, pts, H, W, out_desc);

}

cv::Mat SuperPointOnnx::extractDescriptors(const cv::Mat& gray,
                                           const std::vector<cv::Point2f>& pts) {
    cv::Mat out;
    extractDescriptors(gray, pts, out);
    return out;
}

SuperPointOnnx::Result SuperPointOnnx::process(const cv::Mat& gray) {
    const int H = gray.rows;
    const int W = gray.cols;
    const int64_t input_shape[4] = {1, 1, H, W};
    size_t input_size = static_cast<size_t>(H) * static_cast<size_t>(W);

    // Create tensor view on image data (no extra copy).
    Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
        memory_info_, const_cast<float*>(gray.ptr<float>()), input_size,
        input_shape, 4);

    std::vector<Ort::Value> output_tensors;
    try {
        output_tensors = session_.Run(Ort::RunOptions{nullptr},
                                      input_names_.data(), &input_tensor, 1,
                                      output_names_full_.data(), output_names_full_.size());
    } catch (const Ort::Exception& e) {
        if (use_gpu_) {
            std::cerr << "[SuperPointOnnx] CUDA run failed, fallback to CPU: "
                      << e.what() << std::endl;
            // Re-create session without CUDA EP
            use_gpu_ = false;
            Ort::SessionOptions cpu_options;
            cpu_options.SetGraphOptimizationLevel(ORT_ENABLE_ALL);
            cpu_options.SetIntraOpNumThreads(0);
            session_ = Ort::Session(env_, model_path_.c_str(), cpu_options);
            output_tensors = session_.Run(Ort::RunOptions{nullptr},
                                          input_names_.data(), &input_tensor, 1,
                                          output_names_full_.data(), output_names_full_.size());
        } else {
            throw;
        }
    }

    // semi: [1, 65, Hc, Wc]
    const float* semi = output_tensors[0].GetTensorData<float>();
    auto semi_shape = output_tensors[0].GetTensorTypeAndShapeInfo().GetShape();
    int Hc = static_cast<int>(semi_shape[2]);
    int Wc = static_cast<int>(semi_shape[3]);
    // std::cout << "[SuperPointOnnx] process: Hc=" << Hc << " Wc=" << Wc << std::endl;

    // desc: [1, 256, Hc, Wc]
    const float* coarse_desc = output_tensors[1].GetTensorData<float>();

    // Heatmap construction
    cv::Mat heatmap = cv::Mat::zeros(Hc * cell_, Wc * cell_, CV_32F);
    std::vector<cv::Point2f> points;
    std::vector<float> confs;
    points.reserve(static_cast<size_t>(Hc * Wc * cell_));
    confs.reserve(points.capacity());

    for (int y = 0; y < Hc; ++y) {
        for (int x = 0; x < Wc; ++x) {
            const int cell_index = y * Wc + x;
            float probs[65];
            float sum_exp = 0.f;
            for (int c = 0; c < 65; ++c) {
                float v = std::exp(semi[(c * Hc + y) * Wc + x]);
                probs[c] = v;
                sum_exp += v;
            }
            float inv_sum = 1.0f / (sum_exp + 1e-5f);
            for (int c = 0; c < 64; ++c) {
                float p = probs[c] * inv_sum;
                int dy = c / cell_;
                int dx = c % cell_;
                int yy = y * cell_ + dy;
                int xx = x * cell_ + dx;
                heatmap.at<float>(yy, xx) = p;
                if (p >= conf_thresh_) {
                    points.emplace_back(static_cast<float>(xx), static_cast<float>(yy));
                    confs.push_back(p);
                }
            }
            (void)cell_index; // silence unused warning
        }
    }

    // NMS
    std::vector<int> keep = nmsFast(points, confs, heatmap.rows, heatmap.cols);

    std::vector<cv::Point2f> pts_nms;
    std::vector<float> confs_nms;
    pts_nms.reserve(keep.size());
    confs_nms.reserve(keep.size());
    for (int idx : keep) {
        const cv::Point2f& p = points[idx];
        if (p.x < border_remove_ || p.x >= (heatmap.cols - border_remove_) ||
            p.y < border_remove_ || p.y >= (heatmap.rows - border_remove_)) {
            continue;
        }
        pts_nms.push_back(p);
        confs_nms.push_back(confs[idx]);
    }

    if (max_kpts_ > 0 && static_cast<int>(pts_nms.size()) > max_kpts_) {
        pts_nms.resize(max_kpts_);
        confs_nms.resize(max_kpts_);
    }

    Result res;
    res.points = std::move(pts_nms);
    res.scores = std::move(confs_nms);
    sampleDescriptors(coarse_desc, Hc, Wc, res.points, H, W, res.descriptors);
    res.heatmap = std::move(heatmap);
    return res;
}

std::vector<int> SuperPointOnnx::nmsFast(const std::vector<cv::Point2f>& pts,
                                         const std::vector<float>& confs,
                                         int H, int W) const {
    std::vector<int> selected;
    const int N = static_cast<int>(pts.size());
    if (N == 0) return selected;

    // Sort by confidence descending.
    std::vector<int> order(N);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        return confs[a] > confs[b];
    });

    cv::Mat1i grid = cv::Mat1i::zeros(H, W);
    cv::Mat1i inds = cv::Mat1i::zeros(H, W);
    for (int i = 0; i < N; ++i) {
        const cv::Point2f& p = pts[order[i]];
        int x = static_cast<int>(std::round(p.x));
        int y = static_cast<int>(std::round(p.y));
        if (x < 0 || x >= W || y < 0 || y >= H) continue;
        grid(y, x) = 1;
        inds(y, x) = order[i];
    }

    int pad = nms_dist_;
    cv::Mat1i grid_padded;
    cv::copyMakeBorder(grid, grid_padded, pad, pad, pad, pad, cv::BORDER_CONSTANT, 0);
    cv::Mat1i inds_padded;
    cv::copyMakeBorder(inds, inds_padded, pad, pad, pad, pad, cv::BORDER_CONSTANT, 0);

    for (int i = 0; i < N; ++i) {
        const cv::Point2f& p = pts[order[i]];
        int x = static_cast<int>(std::round(p.x)) + pad;
        int y = static_cast<int>(std::round(p.y)) + pad;
        if (x < 0 || y < 0 || x >= grid_padded.cols || y >= grid_padded.rows) continue;
        if (grid_padded(y, x) == 1) {
            grid_padded(cv::Range(y - pad, y + pad + 1), cv::Range(x - pad, x + pad + 1)) = 0;
            grid_padded(y, x) = -1;
        }
    }

    // collect surviving points
    for (int y = pad; y < grid_padded.rows - pad; ++y) {
        const int* gp = grid_padded.ptr<int>(y);
        const int* ip = inds_padded.ptr<int>(y);
        for (int x = pad; x < grid_padded.cols - pad; ++x) {
            if (gp[x] == -1) {
                int idx = ip[x - 0];
                selected.push_back(idx);
            }
        }
    }

    // sort selected by confidence descending
    std::sort(selected.begin(), selected.end(), [&](int a, int b) {
        return confs[a] > confs[b];
    });

    return selected;
}

void SuperPointOnnx::sampleDescriptors(const float* coarse_desc, int Hc, int Wc,
                                       const std::vector<cv::Point2f>& pts,
                                       int H, int W, cv::Mat& out_desc) const {
    const int D = 256;
    out_desc = cv::Mat(D, static_cast<int>(pts.size()), CV_32F);
    if (pts.empty()) return;

    const float scale_x = (Wc - 1.f) / static_cast<float>(W);
    const float scale_y = (Hc - 1.f) / static_cast<float>(H);

    const int stride = out_desc.step1(); // number of floats per row
    float* data = out_desc.ptr<float>();

    for (size_t i = 0; i < pts.size(); ++i) {
        float x = pts[i].x * scale_x;
        float y = pts[i].y * scale_y;
        int x0 = static_cast<int>(std::floor(x));
        int y0 = static_cast<int>(std::floor(y));
        int x1 = std::min(x0 + 1, Wc - 1);
        int y1 = std::min(y0 + 1, Hc - 1);
        float dx = x - x0;
        float dy = y - y0;
        float w00 = (1 - dx) * (1 - dy);
        float w01 = (1 - dx) * dy;
        float w10 = dx * (1 - dy);
        float w11 = dx * dy;

        float norm = 0.f;
        for (int d = 0; d < D; ++d) {
            const float* base = coarse_desc + d * Hc * Wc;
            float v00 = base[y0 * Wc + x0];
            float v01 = base[y1 * Wc + x0];
            float v10 = base[y0 * Wc + x1];
            float v11 = base[y1 * Wc + x1];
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
