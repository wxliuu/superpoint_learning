#include "DescOnlyOnnxRunner.h"
#include <numeric>
#include <stdexcept>
#include <iostream>
#include <limits>

DescOnlyOnnxRunner::DescOnlyOnnxRunner(const std::string& model_path,
                                       bool use_cuda,
                                       bool align_corners,
                                       bool do_post_norm)
    : model_path_(model_path), align_corners_(align_corners), do_post_norm_(do_post_norm) {
    input_names_ = {"input", "keypoints"};
    output_names_ = {"desc"};
    initSession(use_cuda);
    if (align_corners_) {
        std::cerr << "[DescOnlyOnnxRunner] Warning: align_corners flag is informational; behavior is fixed by the exported ONNX graph.\n";
    }
}

void DescOnlyOnnxRunner::initSession(bool use_cuda) {
    session_options_.SetGraphOptimizationLevel(ORT_ENABLE_ALL);
    session_options_.SetIntraOpNumThreads(0);
    if (use_cuda) {
        try {
            OrtCUDAProviderOptions cuda_opts{};
            cuda_opts.device_id = 0;
            cuda_opts.cudnn_conv_algo_search = OrtCudnnConvAlgoSearchExhaustive;
            cuda_opts.arena_extend_strategy = 1;
            cuda_opts.gpu_mem_limit = std::numeric_limits<size_t>::max();
            cuda_opts.do_copy_in_default_stream = 1;
            session_options_.AppendExecutionProvider_CUDA(cuda_opts);
        } catch (const Ort::Exception& e) {
            std::cerr << "[DescOnlyOnnxRunner] CUDA EP init failed, fallback to CPU: " << e.what() << std::endl;
        }
    }
    session_ = Ort::Session(env_, model_path_.c_str(), session_options_);
}

void DescOnlyOnnxRunner::run(const cv::Mat& gray,
                             const std::vector<cv::Point2f>& pts,
                             cv::Mat& desc_out) {
    if (gray.empty()) throw std::runtime_error("Input image is empty");
    if (gray.type() != CV_32F || gray.channels() != 1) {
        throw std::runtime_error("Input image must be CV_32F, single channel, in [0,1]");
    }
    const int H = gray.rows;
    const int W = gray.cols;
    const int64_t input_shape[4] = {1, 1, H, W};
    size_t input_size = static_cast<size_t>(H) * static_cast<size_t>(W);

    Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
        mem_info_, const_cast<float*>(gray.ptr<float>()), input_size, input_shape, 4);

    const int64_t M = static_cast<int64_t>(pts.size());
    if (M == 0) {
        desc_out.release();
        return;
    }
    std::vector<float> kp_buf(static_cast<size_t>(M) * 2);
    for (int64_t i = 0; i < M; ++i) {
        kp_buf[2 * i] = pts[static_cast<size_t>(i)].x;
        kp_buf[2 * i + 1] = pts[static_cast<size_t>(i)].y;
    }
    const int64_t kp_shape[4] = {1, 1, M, 2};
    Ort::Value kp_tensor = Ort::Value::CreateTensor<float>(
        mem_info_, kp_buf.data(), kp_buf.size(), kp_shape, 4);

    std::array<Ort::Value, 2> inputs = {std::move(input_tensor), std::move(kp_tensor)};
    auto outputs = session_.Run(Ort::RunOptions{nullptr}, input_names_.data(), inputs.data(), inputs.size(), output_names_.data(), output_names_.size());

    float* out_ptr = outputs[0].GetTensorMutableData<float>();
    std::vector<int64_t> out_shape = outputs[0].GetTensorTypeAndShapeInfo().GetShape(); // [1,256,M]
    if (out_shape.size() != 3 || out_shape[0] != 1 || out_shape[1] != 256 || out_shape[2] != M) {
        throw std::runtime_error("Unexpected desc output shape");
    }
    const int out_m = static_cast<int>(M);
    desc_out = cv::Mat(256, out_m, CV_32F); // rows=256 (dim), cols=M
    float* dst = desc_out.ptr<float>();
    // copy to row-major Mat: index(row=d, col=j) => d*cols + j
    for (int d = 0; d < 256; ++d) {
        float* row = dst + d * out_m;
        const float* src_row = out_ptr + d * out_m;
        std::copy(src_row, src_row + out_m, row);
    }
    if (do_post_norm_) {
        for (int j = 0; j < out_m; ++j) {
            float* col = dst + j; // column j
            float norm = 0.f;
            for (int d = 0; d < 256; ++d) {
                float v = col[d * out_m];
                norm += v * v;
            }
            norm = std::sqrt(std::max(norm, 1e-12f));
            for (int d = 0; d < 256; ++d) {
                col[d * out_m] /= norm;
            }
        }
    }
}
