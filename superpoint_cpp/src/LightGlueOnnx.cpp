#include "LightGlueOnnx.h"

#include <algorithm>
#include <array>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

namespace {
constexpr int kDescDim = 256;

bool selectName(const std::vector<std::string>& names,
                const std::vector<std::string>& candidates,
                std::string& out) {
    for (const auto& cand : candidates) {
        for (const auto& name : names) {
            if (name == cand) {
                out = name;
                return true;
            }
        }
    }
    for (const auto& cand : candidates) {
        for (const auto& name : names) {
            if (name.find(cand) != std::string::npos) {
                out = name;
                return true;
            }
        }
    }
    return false;
}
} // namespace

LightGlueOnnx::LightGlueOnnx(const std::string& model_path,
                             int max_kpts,
                             bool use_gpu,
                             KeypointNorm norm,
                             float score_thresh)
    : model_path_(model_path),
      use_gpu_(use_gpu),
      max_kpts_(max_kpts),
      norm_mode_(norm),
      score_thresh_(score_thresh) {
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
            std::cerr << "[LightGlueOnnx] CUDA EP init failed, fallback to CPU: "
                      << e.what() << std::endl;
            use_gpu_ = false;
        }
    }

    try {
        session_ = Ort::Session(env_, model_path_.c_str(), session_options_);
    } catch (const Ort::Exception& e) {
        if (use_gpu_) {
            std::cerr << "[LightGlueOnnx] CUDA session creation failed, fallback to CPU: "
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

    loadIoNames();
    resolveIoNames();

    kpts0_buf_.resize(static_cast<size_t>(max_kpts_) * 2);
    kpts1_buf_.resize(static_cast<size_t>(max_kpts_) * 2);
    desc0_buf_.resize(static_cast<size_t>(max_kpts_) * kDescDim);
    desc1_buf_.resize(static_cast<size_t>(max_kpts_) * kDescDim);
}

void LightGlueOnnx::loadIoNames() {
    Ort::AllocatorWithDefaultOptions allocator;
    const size_t num_inputs = session_.GetInputCount();
    input_name_storage_.clear();
    input_name_storage_.reserve(num_inputs);
    for (size_t i = 0; i < num_inputs; ++i) {
        auto name = session_.GetInputNameAllocated(i, allocator);
        input_name_storage_.push_back(name.get());
    }

    const size_t num_outputs = session_.GetOutputCount();
    output_name_storage_.clear();
    output_name_storage_.reserve(num_outputs);
    for (size_t i = 0; i < num_outputs; ++i) {
        auto name = session_.GetOutputNameAllocated(i, allocator);
        output_name_storage_.push_back(name.get());
    }
}

void LightGlueOnnx::resolveIoNames() {
    if (!selectName(input_name_storage_, {"kpts0", "keypoints0"}, name_kpts0_) ||
        !selectName(input_name_storage_, {"kpts1", "keypoints1"}, name_kpts1_) ||
        !selectName(input_name_storage_, {"desc0", "descriptors0"}, name_desc0_) ||
        !selectName(input_name_storage_, {"desc1", "descriptors1"}, name_desc1_)) {
        throw std::runtime_error("[LightGlueOnnx] Failed to resolve input names");
    }

    if (!selectName(output_name_storage_, {"matches0"}, name_matches0_) ||
        !selectName(output_name_storage_, {"matches1"}, name_matches1_) ||
        !selectName(output_name_storage_, {"mscores0", "matching_scores0"}, name_mscores0_) ||
        !selectName(output_name_storage_, {"mscores1", "matching_scores1"}, name_mscores1_)) {
        throw std::runtime_error("[LightGlueOnnx] Failed to resolve output names");
    }

    input_names_ = {name_kpts0_.c_str(), name_kpts1_.c_str(), name_desc0_.c_str(), name_desc1_.c_str()};
    output_names_ = {name_matches0_.c_str(), name_matches1_.c_str(), name_mscores0_.c_str(), name_mscores1_.c_str()};
}

void LightGlueOnnx::packKeypoints(const std::vector<cv::Point2f>& kpts, int n,
                                  int width, int height, std::vector<float>& out) const {
    const float w = (width > 0) ? static_cast<float>(width) : 1.0f;
    const float h = (height > 0) ? static_cast<float>(height) : 1.0f;
    const float inv_w = 1.0f / w;
    const float inv_h = 1.0f / h;
    const float cx = 0.5f * w;
    const float cy = 0.5f * h;
    const float inv_cx = (cx > 1e-6f) ? 1.0f / cx : 0.0f;
    const float inv_cy = (cy > 1e-6f) ? 1.0f / cy : 0.0f;

    for (int i = 0; i < n; ++i) {
        float x = kpts[i].x;
        float y = kpts[i].y;
        switch (norm_mode_) {
        case KeypointNorm::kZeroOne:
            x *= inv_w;
            y *= inv_h;
            break;
        case KeypointNorm::kMinusOneOne:
            x = (x - cx) * inv_cx;
            y = (y - cy) * inv_cy;
            break;
        case KeypointNorm::kNone:
        default:
            break;
        }
        out[static_cast<size_t>(i) * 2] = x;
        out[static_cast<size_t>(i) * 2 + 1] = y;
    }
}

void LightGlueOnnx::packDescriptors(const cv::Mat& desc, int n, std::vector<float>& out) const {
    const int stride = static_cast<int>(desc.step1());
    const float* data = desc.ptr<float>();
    for (int i = 0; i < n; ++i) {
        size_t base = static_cast<size_t>(i) * kDescDim;
        for (int d = 0; d < kDescDim; ++d) {
            out[base + static_cast<size_t>(d)] = data[d * stride + i];
        }
    }
}

bool LightGlueOnnx::match(const std::vector<cv::Point2f>& kpts0, const cv::Mat& desc0,
                          const std::vector<cv::Point2f>& kpts1, const cv::Mat& desc1,
                          const cv::Size& image0_size, const cv::Size& image1_size,
                          std::vector<cv::DMatch>& matches, std::vector<float>& scores) {
    matches.clear();
    scores.clear();

    if (kpts0.empty() || kpts1.empty()) return false;
    if (desc0.empty() || desc1.empty()) return false;
    if (desc0.type() != CV_32F || desc1.type() != CV_32F) {
        throw std::runtime_error("[LightGlueOnnx] descriptors must be CV_32F");
    }
    if (desc0.rows != kDescDim || desc1.rows != kDescDim) {
        std::cerr << "[LightGlueOnnx] descriptor dim mismatch, expect " << kDescDim << std::endl;
        return false;
    }

    const int n0 = std::min({static_cast<int>(kpts0.size()), desc0.cols, max_kpts_});
    const int n1 = std::min({static_cast<int>(kpts1.size()), desc1.cols, max_kpts_});
    if (n0 <= 0 || n1 <= 0) return false;

    packKeypoints(kpts0, n0, image0_size.width, image0_size.height, kpts0_buf_);
    packKeypoints(kpts1, n1, image1_size.width, image1_size.height, kpts1_buf_);
    packDescriptors(desc0, n0, desc0_buf_);
    packDescriptors(desc1, n1, desc1_buf_);

    const int64_t kpts0_shape[3] = {1, n0, 2};
    const int64_t kpts1_shape[3] = {1, n1, 2};
    const int64_t desc0_shape[3] = {1, n0, kDescDim};
    const int64_t desc1_shape[3] = {1, n1, kDescDim};

    std::array<Ort::Value, 4> input_tensors = {
        Ort::Value::CreateTensor<float>(memory_info_, kpts0_buf_.data(),
                                        static_cast<size_t>(n0) * 2, kpts0_shape, 3),
        Ort::Value::CreateTensor<float>(memory_info_, kpts1_buf_.data(),
                                        static_cast<size_t>(n1) * 2, kpts1_shape, 3),
        Ort::Value::CreateTensor<float>(memory_info_, desc0_buf_.data(),
                                        static_cast<size_t>(n0) * kDescDim, desc0_shape, 3),
        Ort::Value::CreateTensor<float>(memory_info_, desc1_buf_.data(),
                                        static_cast<size_t>(n1) * kDescDim, desc1_shape, 3)};

    std::vector<Ort::Value> output_tensors;
    std::vector<std::string> output_tensor_names;
    auto run_with_binding = [&](Ort::Session& sess, std::vector<std::string>& out_names) {
        Ort::IoBinding binding(sess);
        binding.BindInput(name_kpts0_.c_str(), input_tensors[0]);
        binding.BindInput(name_kpts1_.c_str(), input_tensors[1]);
        binding.BindInput(name_desc0_.c_str(), input_tensors[2]);
        binding.BindInput(name_desc1_.c_str(), input_tensors[3]);
        binding.BindOutput(name_matches0_.c_str(), memory_info_);
        binding.BindOutput(name_matches1_.c_str(), memory_info_);
        binding.BindOutput(name_mscores0_.c_str(), memory_info_);
        binding.BindOutput(name_mscores1_.c_str(), memory_info_);
        sess.Run(Ort::RunOptions{nullptr}, binding);
        out_names = binding.GetOutputNames();
        return binding.GetOutputValues();
    };
    try {
        output_tensors = run_with_binding(session_, output_tensor_names);
    } catch (const Ort::Exception& e) {
        if (use_gpu_) {
            std::cerr << "[LightGlueOnnx] CUDA run failed, fallback to CPU: "
                      << e.what() << std::endl;
            use_gpu_ = false;
            Ort::SessionOptions cpu_options;
            cpu_options.SetGraphOptimizationLevel(ORT_ENABLE_ALL);
            cpu_options.SetIntraOpNumThreads(0);
            session_ = Ort::Session(env_, model_path_.c_str(), cpu_options);
            output_tensors = run_with_binding(session_, output_tensor_names);
        } else {
            throw;
        }
    }

    if (output_tensors.size() != output_tensor_names.size()) {
        std::cerr << "[LightGlueOnnx] Output tensor count mismatch: values="
                  << output_tensors.size() << " names=" << output_tensor_names.size() << std::endl;
        return false;
    }

    std::unordered_map<std::string, size_t> name_to_index;
    name_to_index.reserve(output_tensor_names.size());
    for (size_t i = 0; i < output_tensor_names.size(); ++i) {
        name_to_index[output_tensor_names[i]] = i;
    }

    auto get_tensor = [&](const std::string& name) -> const Ort::Value* {
        auto it = name_to_index.find(name);
        if (it == name_to_index.end()) return nullptr;
        return &output_tensors[it->second];
    };

    auto format_shape = [](const std::vector<int64_t>& shape) {
        std::ostringstream oss;
        oss << "[";
        for (size_t i = 0; i < shape.size(); ++i) {
            if (i) oss << ", ";
            oss << shape[i];
        }
        oss << "]";
        return oss.str();
    };

    auto get_shape_elem = [&](const std::string& name, const Ort::Value& tensor, bool do_print) {
        auto info = tensor.GetTensorTypeAndShapeInfo();
        auto shape = info.GetShape();
        size_t elem = info.GetElementCount();
        if (do_print) {
            std::cout << "[LightGlueOnnx] output " << name
                      << " shape=" << format_shape(shape)
                      << " elem_count=" << elem << std::endl;
        }
        return elem;
    };

    const Ort::Value* matches0_tensor = get_tensor(name_matches0_);
    const Ort::Value* matches1_tensor = get_tensor(name_matches1_);
    const Ort::Value* mscores0_tensor = get_tensor(name_mscores0_);
    const Ort::Value* mscores1_tensor = get_tensor(name_mscores1_);
    if (!matches0_tensor || !matches1_tensor || !mscores0_tensor || !mscores1_tensor) {
        std::cerr << "[LightGlueOnnx] Failed to map output tensors by name." << std::endl;
        return false;
    }

    static bool printed = false;
    const bool do_print = !printed;
    if (do_print) {
        printed = true;
    }

    size_t matches0_elem = get_shape_elem(name_matches0_, *matches0_tensor, do_print);
    size_t matches1_elem = get_shape_elem(name_matches1_, *matches1_tensor, do_print);
    size_t mscores0_elem = get_shape_elem(name_mscores0_, *mscores0_tensor, do_print);
    size_t mscores1_elem = get_shape_elem(name_mscores1_, *mscores1_tensor, do_print);

    if (matches0_elem != static_cast<size_t>(n0) || matches1_elem != static_cast<size_t>(n1) ||
        mscores0_elem != static_cast<size_t>(n0) || mscores1_elem != static_cast<size_t>(n1)) {
        std::cerr << "[LightGlueOnnx] Output element_count mismatch: "
                  << "matches0=" << matches0_elem << " (expect " << n0 << "), "
                  << "matches1=" << matches1_elem << " (expect " << n1 << "), "
                  << "mscores0=" << mscores0_elem << " (expect " << n0 << "), "
                  << "mscores1=" << mscores1_elem << " (expect " << n1 << ")."
                  << std::endl;
        return false;
    }

    const int64_t* matches0 = matches0_tensor->GetTensorData<int64_t>();
    const float* scores0 = mscores0_tensor->GetTensorData<float>();

    matches.reserve(static_cast<size_t>(n0));
    scores.reserve(static_cast<size_t>(n0));
    for (int i = 0; i < n0; ++i) {
        const int64_t j = matches0[i];
        if (j < 0 || j >= n1) continue;
        const float sc = scores0 ? scores0[i] : 0.0f;
        if (sc < score_thresh_) continue;
        cv::DMatch m;
        m.queryIdx = i;
        m.trainIdx = static_cast<int>(j);
        m.distance = 1.0f - sc;
        matches.push_back(m);
        scores.push_back(sc);
    }

    return !matches.empty();
}
