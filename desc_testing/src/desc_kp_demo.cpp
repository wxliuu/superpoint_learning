#include <onnxruntime_cxx_api.h>
#include <opencv2/opencv.hpp>
#include <cmath>
#include <numeric>
#include <iostream>
#include <vector>
#include <fstream>

// Helper: L2 normalize columns
static void l2_normalize_cols(std::vector<float>& data, int dim, int n) {
    for (int i = 0; i < n; ++i) {
        double norm = 0.0;
        for (int d = 0; d < dim; ++d) norm += data[i * dim + d] * data[i * dim + d];
        norm = std::sqrt(norm) + 1e-8;
        for (int d = 0; d < dim; ++d) data[i * dim + d] = static_cast<float>(data[i * dim + d] / norm);
    }
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: desc_kp_demo <onnx_path> <image> [align_corners=0] [ref_desc.bin] [ref_kp.bin]" << std::endl;
        return 1;
    }
    std::string onnx_path = argv[1];
    std::string img_path = argv[2];
    bool align_corners = (argc > 3) ? std::atoi(argv[3]) != 0 : false;
    std::string ref_desc_path = (argc > 4) ? argv[4] : "";
    std::string ref_kp_path   = (argc > 5) ? argv[5] : "";

    cv::Mat img = cv::imread(img_path, cv::IMREAD_GRAYSCALE);
    if (img.empty()) {
        std::cerr << "Failed to read image: " << img_path << std::endl;
        return 1;
    }
    img.convertTo(img, CV_32F, 1.0 / 255.0);
    int H = img.rows, W = img.cols;

    std::vector<cv::Point2f> pts;
    if (!ref_kp_path.empty()) {
        std::ifstream fin(ref_kp_path, std::ios::binary);
        if (!fin) { std::cerr << "Failed to open ref kp: " << ref_kp_path << std::endl; return 1; }
        fin.seekg(0, std::ios::end);
        size_t bytes = fin.tellg();
        fin.seekg(0, std::ios::beg);
        size_t count = bytes / sizeof(float);
        if (count % 2 != 0) { std::cerr << "Invalid kp file length" << std::endl; return 1; }
        size_t M = count / 2;
        pts.resize(M);
        std::vector<float> buf(count);
        fin.read(reinterpret_cast<char*>(buf.data()), bytes);
        for (size_t i=0;i<M;++i) pts[i] = cv::Point2f(buf[2*i], buf[2*i+1]);
    } else {
        cv::Ptr<cv::FastFeatureDetector> detector = cv::FastFeatureDetector::create(25, true, cv::FastFeatureDetector::TYPE_9_16);
        std::vector<cv::KeyPoint> kps; detector->detect(img, kps);
        std::sort(kps.begin(), kps.end(), [](const cv::KeyPoint& a, const cv::KeyPoint& b){
            if (a.response != b.response) return a.response > b.response;
            if (a.pt.x != b.pt.x) return a.pt.x < b.pt.x;
            return a.pt.y < b.pt.y;
        });
        const int border_remove = 4;
        pts.reserve(kps.size());
        for (auto& kp : kps) {
            if (kp.pt.x < border_remove || kp.pt.x >= W - border_remove) continue;
            if (kp.pt.y < border_remove || kp.pt.y >= H - border_remove) continue;
            pts.push_back(kp.pt);
            if ((int)pts.size() >= 200) break;
        }
        if (pts.empty()) {
            std::cout << "No keypoints after border filtering." << std::endl;
            return 0;
        }
    }

    Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "sp_desc");
    Ort::SessionOptions so; so.SetIntraOpNumThreads(1);
    Ort::Session session(env, onnx_path.c_str(), so);
    Ort::MemoryInfo mem_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);

    std::array<int64_t,4> img_shape{1,1,H,W};
    std::vector<float> img_buf(img.total());
    std::memcpy(img_buf.data(), img.ptr<float>(), img.total()*sizeof(float));
    Ort::Value img_tensor = Ort::Value::CreateTensor<float>(mem_info, img_buf.data(), img_buf.size(), img_shape.data(), img_shape.size());

    int64_t M = pts.size();
    std::vector<float> kp_buf(M*2);
    for (int i=0;i<M;++i){ kp_buf[2*i]=pts[i].x; kp_buf[2*i+1]=pts[i].y; }
    std::array<int64_t,4> kp_shape{1,1,M,2};
    Ort::Value kp_tensor = Ort::Value::CreateTensor<float>(mem_info, kp_buf.data(), kp_buf.size(), kp_shape.data(), kp_shape.size());

    std::array<const char*,2> input_names = {"input", "keypoints"};
    std::array<const char*,1> output_names = {"desc"};
    std::vector<Ort::Value> input_tensors;
    input_tensors.push_back(std::move(img_tensor));
    input_tensors.push_back(std::move(kp_tensor));
    auto outputs = session.Run(Ort::RunOptions{nullptr}, input_names.data(), input_tensors.data(), 2, output_names.data(), 1);

    float* out_ptr = outputs[0].GetTensorMutableData<float>();
    std::vector<int64_t> out_shape = outputs[0].GetTensorTypeAndShapeInfo().GetShape(); // [1,256,M]
    int out_m = static_cast<int>(out_shape.back());
    // rearrange from [1,256,M] (channel-major) to column-major [256 x M]
    std::vector<float> desc(256 * out_m);
    for (int d = 0; d < 256; ++d) {
        for (int j = 0; j < out_m; ++j) {
            desc[j * 256 + d] = out_ptr[d * out_m + j];
        }
    }
    // safety: normalize columns
    l2_normalize_cols(desc, 256, out_m);

    std::cout << "Image " << W << "x" << H << ", points=" << out_m << " align_corners=" << align_corners << std::endl;
    std::cout << "First descriptor L2 norm: " << std::sqrt(std::inner_product(desc.begin(), desc.begin()+256, desc.begin(), 0.f)) << std::endl;

    if (!ref_desc_path.empty()) {
        std::ifstream fin(ref_desc_path, std::ios::binary);
        if (!fin) { std::cerr << "Failed to open ref desc: " << ref_desc_path << std::endl; return 1; }
        fin.seekg(0, std::ios::end);
        size_t bytes = fin.tellg();
        fin.seekg(0, std::ios::beg);
        size_t count = bytes / sizeof(float);
        if (count != desc.size()) {
            std::cerr << "Ref desc size mismatch. expected " << desc.size() << " got " << count << std::endl;
            return 1;
        }
        std::vector<float> ref_raw(count);
        fin.read(reinterpret_cast<char*>(ref_raw.data()), bytes);
        // ref file stored in channel-major [256,M]; convert to column-major [256 x M]
        std::vector<float> ref(desc.size());
        for (int d = 0; d < 256; ++d) {
            for (int j = 0; j < out_m; ++j) {
                ref[j * 256 + d] = ref_raw[d * out_m + j];
            }
        }
        // assume ref already normalized
        double max_abs = 0, mean_abs = 0, max_cos = 0, mean_cos = 0;
        for (int j = 0; j < out_m; ++j) {
            double dot = 0, norm1 = 0, norm2 = 0;
            for (int d = 0; d < 256; ++d) {
                float a = desc[j*256 + d];
                float b = ref[j*256 + d];
                double diff = std::fabs(a - b);
                max_abs = std::max(max_abs, diff);
                mean_abs += diff;
                dot += a * b;
                norm1 += a * a;
                norm2 += b * b;
            }
            double cos_diff = 1.0 - dot / (std::sqrt(norm1)*std::sqrt(norm2) + 1e-8);
            max_cos = std::max(max_cos, cos_diff);
            mean_cos += cos_diff;
        }
        mean_abs /= (out_m * 256.0);
        mean_cos /= out_m;
        std::cout << "Ref compare: max_abs_diff=" << max_abs << " mean_abs_diff=" << mean_abs << "\n"
                  << "              max_cos_diff=" << max_cos << " mean_cos_diff=" << mean_cos << std::endl;
        if (max_abs < 1e-3 && max_cos < 1e-3) std::cout << "PASS" << std::endl;
        else std::cout << "FAIL" << std::endl;
    }
    return 0;
}
