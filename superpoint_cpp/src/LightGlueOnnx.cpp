#include "LightGlueOnnx.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <tuple>
#include <unordered_map>

namespace {
constexpr int kDescDim = 256;
constexpr float kMatchesScoreTieEps = 1e-3f;
constexpr float kMscoresTieEps = 1e-4f;
constexpr int kMinSepSamples = 16;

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

const char* elemTypeStr(ONNXTensorElementDataType t) {
    switch (t) {
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED: return "UNDEFINED";
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT: return "FLOAT";
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8: return "UINT8";
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8: return "INT8";
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16: return "UINT16";
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT16: return "INT16";
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32: return "INT32";
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64: return "INT64";
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_STRING: return "STRING";
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL: return "BOOL";
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16: return "FLOAT16";
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE: return "DOUBLE";
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT32: return "UINT32";
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT64: return "UINT64";
    default: return "OTHER";
    }
}

bool isIntType(ONNXTensorElementDataType t) {
    return t == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64 || t == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32;
}

bool isFloatType(ONNXTensorElementDataType t) {
    return t == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT || t == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16;
}

std::string formatShape(const std::vector<int64_t>& shape) {
    std::ostringstream oss;
    oss << "[";
    for (size_t i = 0; i < shape.size(); ++i) {
        if (i) oss << ", ";
        oss << shape[i];
    }
    oss << "]";
    return oss.str();
}

// IEEE754 half -> float
float fp16_to_fp32(uint16_t h) {
    const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    uint32_t exp = (static_cast<uint32_t>(h) & 0x7C00u) >> 10;
    uint32_t mant = static_cast<uint32_t>(h) & 0x03FFu;
    uint32_t f;
    if (exp == 0) {
        if (mant == 0) {
            f = sign;
        } else {
            // subnormal
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x03FFu;
            const uint32_t exp_f = (exp + (127 - 15)) << 23;
            const uint32_t mant_f = mant << 13;
            f = sign | exp_f | mant_f;
        }
    } else if (exp == 0x1Fu) {
        // inf/NaN
        f = sign | 0x7F800000u | (mant << 13);
    } else {
        const uint32_t exp_f = (exp + (127 - 15)) << 23;
        const uint32_t mant_f = mant << 13;
        f = sign | exp_f | mant_f;
    }
    float out;
    std::memcpy(&out, &f, sizeof(out));
    return out;
}

struct OutputInfo {
    std::string name;
    ONNXTensorElementDataType elem_type = ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
    std::vector<int64_t> shape;
    size_t elem_count = 0;
};

OutputInfo getOutputInfo(const std::string& name, const Ort::Value& v) {
    OutputInfo info;
    info.name = name;
    if (!v.IsTensor()) return info;
    auto ti = v.GetTensorTypeAndShapeInfo();
    info.elem_type = ti.GetElementType();
    info.shape = ti.GetShape();
    info.elem_count = ti.GetElementCount();
    return info;
}

void dumpBoundOutputs(const std::vector<std::string>& names, const std::vector<Ort::Value>& values) {
    std::cerr << "[LightGlueOnnx] Bound outputs (count=" << names.size() << "):" << std::endl;
    for (size_t i = 0; i < names.size() && i < values.size(); ++i) {
        OutputInfo info = getOutputInfo(names[i], values[i]);
        std::cerr << "  [" << i << "] name=" << info.name
                  << " type=" << elemTypeStr(info.elem_type)
                  << " shape=" << formatShape(info.shape)
                  << " elem_count=" << info.elem_count
                  << std::endl;
    }
}

bool loadMatchesVec(const Ort::Value& v, std::vector<int64_t>& out) {
    if (!v.IsTensor()) return false;
    auto ti = v.GetTensorTypeAndShapeInfo();
    const auto t = ti.GetElementType();
    const size_t n = ti.GetElementCount();
    out.resize(n);
    if (t == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64) {
        const int64_t* p = v.GetTensorData<int64_t>();
        std::copy(p, p + n, out.begin());
        return true;
    }
    if (t == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32) {
        const int32_t* p = v.GetTensorData<int32_t>();
        for (size_t i = 0; i < n; ++i) out[i] = static_cast<int64_t>(p[i]);
        return true;
    }
    return false;
}

bool loadScoresVec(const Ort::Value& v, std::vector<float>& out) {
    if (!v.IsTensor()) return false;
    auto ti = v.GetTensorTypeAndShapeInfo();
    const auto t = ti.GetElementType();
    const size_t n = ti.GetElementCount();
    out.resize(n);
    if (t == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
        const float* p = v.GetTensorData<float>();
        std::copy(p, p + n, out.begin());
        return true;
    }
    if (t == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16) {
        const Ort::Float16_t* p = v.GetTensorData<Ort::Float16_t>();
        for (size_t i = 0; i < n; ++i) out[i] = fp16_to_fp32(p[i].val);
        return true;
    }
    return false;
}

float matchesRangeScore(const std::vector<int64_t>& m, int n_other) {
    size_t valid = 0;
    size_t in_range = 0;
    for (int64_t v : m) {
        if (v < 0) continue; // -1 means unmatched
        ++valid;
        if (v < n_other) ++in_range;
    }
    return static_cast<float>(in_range) / static_cast<float>(std::max<size_t>(valid, 1));
}

size_t mutualCount(const std::vector<int64_t>& m0, const std::vector<int64_t>& m1, int n0, int n1) {
    size_t cnt = 0;
    const size_t nn0 = static_cast<size_t>(n0);
    for (size_t i = 0; i < nn0 && i < m0.size(); ++i) {
        const int64_t j = m0[i];
        if (j < 0 || j >= n1) continue;
        const size_t uj = static_cast<size_t>(j);
        if (uj < m1.size() && m1[uj] == static_cast<int64_t>(i)) ++cnt;
    }
    return cnt;
}

// sep = (mean(matched)-mean(unmatched)) with min sample constraint and finite filtering.
struct SepInfo {
    float sep = 0.0f;
    size_t cnt_m = 0;
    size_t cnt_u = 0;
    bool ok() const {
        return cnt_m >= static_cast<size_t>(kMinSepSamples) && cnt_u >= static_cast<size_t>(kMinSepSamples);
    }
};

SepInfo separationScoreInfo(const std::vector<float>& s, const std::vector<int64_t>& matches) {
    double sum_m = 0.0, sum_u = 0.0;
    size_t cnt_m = 0, cnt_u = 0;
    const size_t n = std::min(s.size(), matches.size());
    for (size_t i = 0; i < n; ++i) {
        const float v = s[i];
        if (!std::isfinite(v)) continue;
        if (matches[i] >= 0) {
            sum_m += v;
            ++cnt_m;
        } else {
            sum_u += v;
            ++cnt_u;
        }
    }
    SepInfo out;
    out.cnt_m = cnt_m;
    out.cnt_u = cnt_u;
    if (!out.ok()) {
        out.sep = 0.0f;
        return out;
    }
    const double mean_m = sum_m / static_cast<double>(cnt_m);
    const double mean_u = sum_u / static_cast<double>(cnt_u);
    out.sep = static_cast<float>(mean_m - mean_u);
    return out;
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

    input_names_ = {name_kpts0_.c_str(), name_kpts1_.c_str(), name_desc0_.c_str(), name_desc1_.c_str()};

    fallback_mode_ = false;
    fallback_output_names_.clear();
    has_reverse_outputs_ = true;

    const bool ok_by_name =
        selectName(output_name_storage_, {"matches0"}, name_matches0_) &&
        selectName(output_name_storage_, {"matches1"}, name_matches1_) &&
        selectName(output_name_storage_, {"mscores0", "matching_scores0"}, name_mscores0_) &&
        selectName(output_name_storage_, {"mscores1", "matching_scores1"}, name_mscores1_);

    if (!ok_by_name) {
        std::cerr << "[LightGlueOnnx] resolve outputs by name failed, fallback by output_count." << std::endl;
        const size_t out_n = output_name_storage_.size();
        std::cerr << "[LightGlueOnnx] Model outputs (count=" << out_n << "):" << std::endl;
        for (size_t i = 0; i < out_n; ++i) {
            try {
                std::string line = "  [" + std::to_string(i) + "] name=" + output_name_storage_[i];
                auto type_info = session_.GetOutputTypeInfo(i);
                if (type_info.GetONNXType() == ONNX_TYPE_TENSOR) {
                    auto ti = type_info.GetTensorTypeAndShapeInfo();
                    line += " type=";
                    line += elemTypeStr(ti.GetElementType());
                    line += " shape=";
                    line += formatShape(ti.GetShape());
                    line += " elem_count=";
                    line += std::to_string(ti.GetElementCount());
                } else {
                    line += " type=NON_TENSOR";
                }
                std::cerr << line << std::endl;
            } catch (...) {
                std::cerr << "  [" << i << "] name=" << output_name_storage_[i] << std::endl;
            }
        }

        name_matches0_.clear();
        name_matches1_.clear();
        name_mscores0_.clear();
        name_mscores1_.clear();

        if (out_n == 4) {
            has_reverse_outputs_ = true;
            fallback_mode_ = true;
            fallback_output_names_ = output_name_storage_;
        } else if (out_n == 2) {
            has_reverse_outputs_ = false;
            fallback_mode_ = true;
            fallback_output_names_ = output_name_storage_;
            static bool printed_two = false;
            if (!printed_two) {
                printed_two = true;
                std::cerr << "[LightGlueOnnx] only 2 outputs; mutual check disabled; one-way matching."
                          << std::endl;
            }
        } else {
            std::ostringstream oss;
            oss << "[LightGlueOnnx] unsupported output_count=" << out_n;
            throw std::runtime_error(oss.str());
        }
    }

    // output_names_ is currently not used by IoBinding::Run(), but keep it coherent for future use.
    output_names_.clear();
    if (!fallback_mode_) {
        output_names_.push_back(name_matches0_.c_str());
        output_names_.push_back(name_mscores0_.c_str());
        if (has_reverse_outputs_) {
            output_names_.push_back(name_matches1_.c_str());
            output_names_.push_back(name_mscores1_.c_str());
        }
    }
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
        if (fallback_mode_) {
            for (const auto& out_name : fallback_output_names_) {
                binding.BindOutput(out_name.c_str(), memory_info_);
            }
        } else {
            binding.BindOutput(name_matches0_.c_str(), memory_info_);
            binding.BindOutput(name_mscores0_.c_str(), memory_info_);
            if (has_reverse_outputs_) {
                binding.BindOutput(name_matches1_.c_str(), memory_info_);
                binding.BindOutput(name_mscores1_.c_str(), memory_info_);
            }
        }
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
            loadIoNames();
            resolveIoNames();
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

    static bool printed = false;
    const bool do_print = !printed;
    if (do_print) {
        printed = true;
    }

    if (do_print) {
        dumpBoundOutputs(output_tensor_names, output_tensors);
    }

    // Resolve semantic outputs: matches0/mscores0[/matches1/mscores1]
    size_t idx_matches0 = std::numeric_limits<size_t>::max();
    size_t idx_mscores0 = std::numeric_limits<size_t>::max();
    size_t idx_matches1 = std::numeric_limits<size_t>::max();
    size_t idx_mscores1 = std::numeric_limits<size_t>::max();
    bool have_reverse = has_reverse_outputs_;
    bool matches0_is_pairs = false;
    size_t pairs_k = 0;

    auto resolve_by_name = [&]() -> bool {
        std::unordered_map<std::string, size_t> name_to_index;
        name_to_index.reserve(output_tensor_names.size());
        for (size_t i = 0; i < output_tensor_names.size(); ++i) name_to_index[output_tensor_names[i]] = i;
        auto find_idx = [&](const std::string& name, size_t& out_idx) -> bool {
            auto it = name_to_index.find(name);
            if (it == name_to_index.end()) return false;
            out_idx = it->second;
            return true;
        };
        if (!find_idx(name_matches0_, idx_matches0) || !find_idx(name_mscores0_, idx_mscores0)) return false;
        if (have_reverse) {
            if (!find_idx(name_matches1_, idx_matches1) || !find_idx(name_mscores1_, idx_mscores1)) return false;
        }
        return true;
    };

    auto resolve_fallback = [&]() -> bool {
        const size_t out_n = output_tensors.size();
        if (out_n != 2 && out_n != 4) {
            std::cerr << "[LightGlueOnnx] fallback: unsupported output_count=" << out_n << std::endl;
            return false;
        }

        // Precompute meta + candidate lists.
        std::vector<OutputInfo> infos;
        infos.reserve(out_n);
        std::vector<size_t> int_idx, float_idx;
        for (size_t i = 0; i < out_n; ++i) {
            OutputInfo info = getOutputInfo(output_tensor_names[i], output_tensors[i]);
            infos.push_back(info);
            if (isIntType(info.elem_type)) int_idx.push_back(i);
            if (isFloatType(info.elem_type)) float_idx.push_back(i);
        }

        if (out_n == 2) {
            have_reverse = false;
            idx_matches0 = 0;
            idx_mscores0 = 1; // default index fallback: 0=matches, 1=scores

            auto dtype_ok = [&](size_t mi, size_t si) -> bool {
                if (mi >= infos.size() || si >= infos.size()) return false;
                return isIntType(infos[mi].elem_type) && isFloatType(infos[si].elem_type);
            };

            // If default index mapping does not satisfy int/float but swapped does, swap.
            if (!dtype_ok(idx_matches0, idx_mscores0) && dtype_ok(1, 0)) {
                std::cerr << "[LightGlueOnnx] fallback(2): index default does not match dtype; swapping outputs."
                          << std::endl;
                idx_matches0 = 1;
                idx_mscores0 = 0;
            }

            if (!dtype_ok(idx_matches0, idx_mscores0)) {
                std::cerr << "[LightGlueOnnx] fallback(2): cannot infer matches/scores by dtype." << std::endl;
                return false;
            }

            // Mode A: index-vector matches
            if (infos[idx_matches0].elem_count == static_cast<size_t>(n0) &&
                infos[idx_mscores0].elem_count == static_cast<size_t>(n0)) {
                matches0_is_pairs = false;
                pairs_k = 0;
                return true;
            }

            // Mode B: pairs matches (Kx2), scores length K
            const size_t m_elem = infos[idx_matches0].elem_count;
            const size_t s_elem = infos[idx_mscores0].elem_count;
            const bool last_dim_2 = !infos[idx_matches0].shape.empty() && infos[idx_matches0].shape.back() == 2;
            if (last_dim_2 && (m_elem % 2 == 0)) {
                const size_t k = m_elem / 2;
                if (k == s_elem && k > 0) {
                    matches0_is_pairs = true;
                    pairs_k = k;
                    static bool printed_pairs = false;
                    if (!printed_pairs) {
                        printed_pairs = true;
                        std::cerr << "[LightGlueOnnx] fallback(2): detected pairs matches0 [...,2]; enabling pairs mode."
                                  << std::endl;
                    }
                    return true;
                }
            }

            std::cerr << "[LightGlueOnnx] fallback(2): neither index-vector nor pairs mode validation passed."
                      << std::endl;
            return false;
        }

        // out_n == 4: need 2 int + 2 float
        have_reverse = true;
        if (int_idx.size() != 2 || float_idx.size() != 2) {
            std::cerr << "[LightGlueOnnx] fallback(4): expect 2 int + 2 float outputs, got int="
                      << int_idx.size() << " float=" << float_idx.size() << std::endl;
            return false;
        }

        // If element_count can uniquely disambiguate, do it first.
        auto find_by_elem = [&](const std::vector<size_t>& candidates, size_t elem) -> size_t {
            size_t found = std::numeric_limits<size_t>::max();
            for (size_t i : candidates) {
                if (infos[i].elem_count == elem) {
                    if (found != std::numeric_limits<size_t>::max()) return std::numeric_limits<size_t>::max(); // non-unique
                    found = i;
                }
            }
            return found;
        };

        const size_t n0u = static_cast<size_t>(n0);
        const size_t n1u = static_cast<size_t>(n1);
        const size_t int_n0 = find_by_elem(int_idx, n0u);
        const size_t int_n1 = find_by_elem(int_idx, n1u);
        const size_t flt_n0 = find_by_elem(float_idx, n0u);
        const size_t flt_n1 = find_by_elem(float_idx, n1u);

        const bool elem_unique =
            int_n0 != std::numeric_limits<size_t>::max() &&
            int_n1 != std::numeric_limits<size_t>::max() &&
            flt_n0 != std::numeric_limits<size_t>::max() &&
            flt_n1 != std::numeric_limits<size_t>::max() &&
            int_n0 != int_n1 &&
            flt_n0 != flt_n1;

        if (elem_unique && n0 != n1) {
            idx_matches0 = int_n0;
            idx_matches1 = int_n1;
            idx_mscores0 = flt_n0;
            idx_mscores1 = flt_n1;
            return true;
        }

        // Ambiguous: try both assignments for matches.
        std::vector<int64_t> m_a, m_b;
        if (!loadMatchesVec(output_tensors[int_idx[0]], m_a) || !loadMatchesVec(output_tensors[int_idx[1]], m_b)) {
            std::cerr << "[LightGlueOnnx] fallback(4): failed to load matches candidates." << std::endl;
            return false;
        }

        auto eval_assignment = [&](bool a_is_m0) {
            const std::vector<int64_t>& m0 = a_is_m0 ? m_a : m_b;
            const std::vector<int64_t>& m1 = a_is_m0 ? m_b : m_a;
            const float s0 = matchesRangeScore(m0, n1);
            const float s1 = matchesRangeScore(m1, n0);
            const float sum = s0 + s1;
            const size_t mutual = mutualCount(m0, m1, n0, n1);
            return std::make_tuple(sum, mutual);
        };

        auto [sum_a, mutual_a] = eval_assignment(true);
        auto [sum_b, mutual_b] = eval_assignment(false);

        bool a_is_m0 = true;
        if (sum_b > sum_a + kMatchesScoreTieEps) {
            a_is_m0 = false;
            std::cerr << "[LightGlueOnnx] fallback(4): chose matches assignment by range-score." << std::endl;
        } else if (std::fabs(sum_a - sum_b) < kMatchesScoreTieEps) {
            // tie-breaker: mutual count
            if (mutual_b > mutual_a) a_is_m0 = false;
            std::cerr << "[LightGlueOnnx] fallback(4): matches range-score tie, using mutual_cnt tie-breaker"
                      << " (A=" << mutual_a << ", B=" << mutual_b << ")." << std::endl;
            if (mutual_a == mutual_b) {
                std::cerr << "[LightGlueOnnx] fallback(4): cannot reliably distinguish matches assignment; "
                             "keeping default candidate order. mutual check may be low."
                          << std::endl;
            }
        }

        idx_matches0 = a_is_m0 ? int_idx[0] : int_idx[1];
        idx_matches1 = a_is_m0 ? int_idx[1] : int_idx[0];

        // Scores assignment: if element_count disambiguates, use it; else use sep tie-breaker.
        const bool flt_elem_unique =
            flt_n0 != std::numeric_limits<size_t>::max() &&
            flt_n1 != std::numeric_limits<size_t>::max() &&
            flt_n0 != flt_n1;

        if (flt_elem_unique && n0 != n1) {
            idx_mscores0 = flt_n0;
            idx_mscores1 = flt_n1;
            return true;
        }

        std::vector<float> s_a, s_b;
        if (!loadScoresVec(output_tensors[float_idx[0]], s_a) || !loadScoresVec(output_tensors[float_idx[1]], s_b)) {
            std::cerr << "[LightGlueOnnx] fallback(4): failed to load mscores candidates." << std::endl;
            return false;
        }

        // Determine matches vectors for scoring with the chosen assignment.
        const std::vector<int64_t>& m0 = a_is_m0 ? m_a : m_b;
        const std::vector<int64_t>& m1 = a_is_m0 ? m_b : m_a;

        auto eval_scores_assignment = [&](bool a_is_s0) {
            const std::vector<float>& s0 = a_is_s0 ? s_a : s_b;
            const std::vector<float>& s1 = a_is_s0 ? s_b : s_a;
            const SepInfo sep0 = separationScoreInfo(s0, m0);
            const SepInfo sep1 = separationScoreInfo(s1, m1);
            if (do_print) {
                if (!sep0.ok()) {
                    std::cerr << "[LightGlueOnnx] fallback(4): mscores separation sample too small for side0 "
                              << "(matched=" << sep0.cnt_m << ", unmatched=" << sep0.cnt_u
                              << ", min=" << kMinSepSamples << ")." << std::endl;
                }
                if (!sep1.ok()) {
                    std::cerr << "[LightGlueOnnx] fallback(4): mscores separation sample too small for side1 "
                              << "(matched=" << sep1.cnt_m << ", unmatched=" << sep1.cnt_u
                              << ", min=" << kMinSepSamples << ")." << std::endl;
                }
            }
            return sep0.sep + sep1.sep;
        };

        const float sep_a = eval_scores_assignment(true);
        const float sep_b = eval_scores_assignment(false);
        bool a_is_s0 = true;
        if (sep_b > sep_a + kMscoresTieEps) {
            a_is_s0 = false;
            std::cerr << "[LightGlueOnnx] fallback(4): chose mscores assignment by separation score." << std::endl;
        } else if (std::fabs(sep_a - sep_b) < kMscoresTieEps) {
            std::cerr << "[LightGlueOnnx] fallback(4): cannot reliably distinguish mscores assignment; "
                         "keeping default candidate order. This may affect score thresholding/mean_score."
                      << std::endl;
        } else {
            std::cerr << "[LightGlueOnnx] fallback(4): chose mscores assignment by separation score." << std::endl;
        }

        idx_mscores0 = a_is_s0 ? float_idx[0] : float_idx[1];
        idx_mscores1 = a_is_s0 ? float_idx[1] : float_idx[0];
        return true;
    };

    const bool ok_resolve = fallback_mode_ ? resolve_fallback() : resolve_by_name();
    if (!ok_resolve) {
        std::cerr << "[LightGlueOnnx] Failed to resolve output tensors." << std::endl;
        dumpBoundOutputs(output_tensor_names, output_tensors);
        return false;
    }

    const Ort::Value& matches0_tensor = output_tensors[idx_matches0];
    const Ort::Value& mscores0_tensor = output_tensors[idx_mscores0];
    const Ort::Value* matches1_tensor = have_reverse ? &output_tensors[idx_matches1] : nullptr;
    const Ort::Value* mscores1_tensor = have_reverse ? &output_tensors[idx_mscores1] : nullptr;

    // Validate element_count as final guard.
    auto elem_of = [&](const Ort::Value& v) -> size_t {
        return v.GetTensorTypeAndShapeInfo().GetElementCount();
    };
    const size_t m0_elem = elem_of(matches0_tensor);
    const size_t s0_elem = elem_of(mscores0_tensor);
    if (!matches0_is_pairs) {
        if (m0_elem != static_cast<size_t>(n0) || s0_elem != static_cast<size_t>(n0)) {
            std::cerr << "[LightGlueOnnx] Output element_count mismatch: matches0=" << m0_elem
                      << " mscores0=" << s0_elem << " (expect " << n0 << ")." << std::endl;
            dumpBoundOutputs(output_tensor_names, output_tensors);
            return false;
        }
    } else {
        // pairs mode: matches0 is Kx2 (elem_count=2*K), scores length K
        if (m0_elem != pairs_k * 2 || s0_elem != pairs_k) {
            std::cerr << "[LightGlueOnnx] Output element_count mismatch (pairs mode): matches0=" << m0_elem
                      << " mscores0=" << s0_elem << " (expect matches0=" << (pairs_k * 2)
                      << ", mscores0=" << pairs_k << ")." << std::endl;
            dumpBoundOutputs(output_tensor_names, output_tensors);
            return false;
        }
    }
    if (have_reverse) {
        const size_t m1_elem = elem_of(*matches1_tensor);
        const size_t s1_elem = elem_of(*mscores1_tensor);
        if (m1_elem != static_cast<size_t>(n1) || s1_elem != static_cast<size_t>(n1)) {
            std::cerr << "[LightGlueOnnx] Output element_count mismatch: matches1=" << m1_elem
                      << " mscores1=" << s1_elem << " (expect " << n1 << ")." << std::endl;
            dumpBoundOutputs(output_tensor_names, output_tensors);
            return false;
        }
    }

    // Load data (dtype-safe)
    std::vector<int64_t> matches0_vec;
    std::vector<float> scores0_vec;
    if (!loadMatchesVec(matches0_tensor, matches0_vec) || !loadScoresVec(mscores0_tensor, scores0_vec)) {
        std::cerr << "[LightGlueOnnx] Failed to load matches0/mscores0 data (dtype unsupported?)." << std::endl;
        return false;
    }

    std::vector<int64_t> matches1_vec;
    std::vector<float> scores1_vec;
    if (have_reverse) {
        if (!loadMatchesVec(*matches1_tensor, matches1_vec) || !loadScoresVec(*mscores1_tensor, scores1_vec)) {
            std::cerr << "[LightGlueOnnx] Failed to load matches1/mscores1 data (dtype unsupported?)." << std::endl;
            return false;
        }
    }

    if (!matches0_is_pairs) {
        matches.reserve(static_cast<size_t>(n0));
        scores.reserve(static_cast<size_t>(n0));
        for (int i = 0; i < n0; ++i) {
            const int64_t j =
                (static_cast<size_t>(i) < matches0_vec.size()) ? matches0_vec[static_cast<size_t>(i)] : -1;
            if (j < 0 || j >= n1) continue;
            float sc = (static_cast<size_t>(i) < scores0_vec.size()) ? scores0_vec[static_cast<size_t>(i)] : 0.0f;
            if (have_reverse) {
                const size_t uj = static_cast<size_t>(j);
                if (uj >= matches1_vec.size() || matches1_vec[uj] != i) continue;
                const float sc1 = (uj < scores1_vec.size()) ? scores1_vec[uj] : 0.0f;
                sc = std::min(sc, sc1);
            }
            if (sc < score_thresh_) continue;
            cv::DMatch m;
            m.queryIdx = i;
            m.trainIdx = static_cast<int>(j);
            m.distance = 1.0f - sc;
            matches.push_back(m);
            scores.push_back(sc);
        }
    } else {
        // pairs mode is only valid when have_reverse==false (2-output model)
        std::vector<int64_t> best_j(static_cast<size_t>(n0), -1);
        std::vector<float> best_sc(static_cast<size_t>(n0), -std::numeric_limits<float>::infinity());

        const size_t K = pairs_k;
        for (size_t k = 0; k < K; ++k) {
            const size_t base = k * 2;
            if (base + 1 >= matches0_vec.size() || k >= scores0_vec.size()) break;
            const int64_t i64 = matches0_vec[base];
            const int64_t j64 = matches0_vec[base + 1];
            if (i64 < 0 || j64 < 0) continue;
            if (i64 >= n0 || j64 >= n1) continue;
            const float sc = scores0_vec[k];
            if (sc < score_thresh_) continue;
            const size_t ui = static_cast<size_t>(i64);
            if (sc > best_sc[ui]) {
                best_sc[ui] = sc;
                best_j[ui] = j64;
            }
        }

        matches.reserve(static_cast<size_t>(n0));
        scores.reserve(static_cast<size_t>(n0));
        for (int i = 0; i < n0; ++i) {
            const int64_t j = best_j[static_cast<size_t>(i)];
            if (j < 0) continue;
            const float sc = best_sc[static_cast<size_t>(i)];
            if (!std::isfinite(sc) || sc < score_thresh_) continue;
            cv::DMatch m;
            m.queryIdx = i;
            m.trainIdx = static_cast<int>(j);
            m.distance = 1.0f - sc;
            matches.push_back(m);
            scores.push_back(sc);
        }
    }

    return !matches.empty();
}
