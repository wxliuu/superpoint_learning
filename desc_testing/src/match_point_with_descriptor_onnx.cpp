#include <opencv2/opencv.hpp>
#include <chrono>
#include <iostream>
#include <filesystem>
#include <fstream>
#include "DescOnlyOnnxRunner.h"
#include "Matcher.h"

using Clock = std::chrono::steady_clock;
namespace fs = std::filesystem;

struct Options {
    std::string model = "desc_testing/output/superpoint_desc_kp.onnx";
    std::string img1 = "assets/image1a.png";
    std::string img2 = "assets/image2a.png";
    int max_points = 200;
    int border_remove = 4;
    int fast_thresh = 25;
    bool use_cuda = false;
    bool align_corners = false; // for logging; model is fixed
    bool no_display = false;
    std::string ref_desc;
    std::string ref_kp;
};

static void parseArgs(int argc, char** argv, Options& opt) {
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&](int& idx)->std::string { if (idx+1 >= argc) throw std::runtime_error("missing value for " + a); return argv[++idx];};
        if (a == "--model") opt.model = next(i);
        else if (a == "--img1") opt.img1 = next(i);
        else if (a == "--img2") opt.img2 = next(i);
        else if (a == "--max_points") opt.max_points = std::stoi(next(i));
        else if (a == "--border_remove") opt.border_remove = std::stoi(next(i));
        else if (a == "--fast_thresh") opt.fast_thresh = std::stoi(next(i));
        else if (a == "--use_cuda") opt.use_cuda = true;
        else if (a == "--align_corners") opt.align_corners = true;
        else if (a == "--no_display") opt.no_display = true;
        else if (a == "--ref_desc") opt.ref_desc = next(i);
        else if (a == "--ref_kp") opt.ref_kp = next(i);
        else {
            std::cerr << "Unknown arg: " << a << std::endl;
            throw std::runtime_error("bad arg");
        }
    }
}

static std::vector<cv::Point2f> detectFast(const cv::Mat& gray, int max_points, int border_remove, int fast_thresh) {
    cv::Ptr<cv::FastFeatureDetector> detector = cv::FastFeatureDetector::create(fast_thresh, true, cv::FastFeatureDetector::TYPE_9_16);
    std::vector<cv::KeyPoint> kps;
    detector->detect(gray, kps);
    // sort response↓, x↑, y↑
    std::sort(kps.begin(), kps.end(), [](const cv::KeyPoint& a, const cv::KeyPoint& b){
        if (a.response != b.response) return a.response > b.response;
        if (a.pt.x != b.pt.x) return a.pt.x < b.pt.x;
        return a.pt.y < b.pt.y;
    });
    std::vector<cv::Point2f> pts;
    pts.reserve(std::min<int>(max_points, kps.size()));
    const int H = gray.rows, W = gray.cols;
    for (const auto& kp : kps) {
        if (kp.pt.x < border_remove || kp.pt.x >= W - border_remove) continue;
        if (kp.pt.y < border_remove || kp.pt.y >= H - border_remove) continue;
        pts.push_back(kp.pt);
        if ((int)pts.size() >= max_points) break;
    }
    return pts;
}

static void compareWithRef(const cv::Mat& desc, const std::string& ref_desc_path, const std::string& ref_kp_path) {
    if (ref_desc_path.empty() || ref_kp_path.empty()) return;
    std::ifstream fd(ref_desc_path, std::ios::binary);
    std::ifstream fk(ref_kp_path, std::ios::binary);
    if (!fd || !fk) {
        std::cerr << "[WARN] cannot open ref files for comparison" << std::endl;
        return;
    }
    fd.seekg(0, std::ios::end); size_t bytes = fd.tellg(); fd.seekg(0, std::ios::beg);
    size_t count = bytes / sizeof(float);
    if (count % 256 != 0) { std::cerr << "[WARN] ref desc size mismatch" << std::endl; return; }
    size_t M = count / 256;
    // optional: verify keypoint count
    fk.seekg(0, std::ios::end); size_t kp_bytes = fk.tellg(); fk.seekg(0, std::ios::beg);
    size_t kp_count = kp_bytes / sizeof(float) / 2;
    if (kp_bytes / sizeof(float) % 2 != 0 || kp_count != M) {
        std::cerr << "[WARN] ref kp count mismatch (" << kp_count << " vs " << M << "), skip compare" << std::endl;
        return;
    }
    std::vector<float> ref_raw(count);
    fd.read(reinterpret_cast<char*>(ref_raw.data()), bytes);
    // ref stored channel-major [256,M], convert to column-major 256xM
    std::vector<float> ref(desc.rows * desc.cols); // row-major 256 x M
    for (size_t d = 0; d < 256; ++d) {
        float* row = ref.data() + d * M;
        const float* src = ref_raw.data() + d * M;
        std::copy(src, src + M, row);
    }
    if (desc.cols != (int)M) { std::cerr << "[WARN] ref M mismatch" << std::endl; return; }

    const float* a = desc.ptr<float>();
    const float* b = ref.data();
    double max_abs = 0, mean_abs = 0, max_cos = 0, mean_cos = 0;
    for (int j = 0; j < desc.cols; ++j) {
        double dot = 0, n1 = 0, n2 = 0;
        for (int d = 0; d < 256; ++d) {
            float va = a[d*desc.cols + j];
            float vb = b[d*desc.cols + j];
            double diff = std::fabs(va - vb);
            max_abs = std::max(max_abs, diff);
            mean_abs += diff;
            dot += va * vb;
            n1 += va * va;
            n2 += vb * vb;
        }
        double cos_diff = 1.0 - dot / (std::sqrt(n1) * std::sqrt(n2) + 1e-8);
        max_cos = std::max(max_cos, cos_diff);
        mean_cos += cos_diff;
    }
    mean_abs /= (desc.cols * 256.0);
    mean_cos /= desc.cols;
    std::cout << "Ref compare: max_abs_diff=" << max_abs << " mean_abs_diff=" << mean_abs << "\n"
              << "             max_cos_diff=" << max_cos << " mean_cos_diff=" << mean_cos << std::endl;
    if (max_abs < 1e-3 && max_cos < 1e-3) std::cout << "PASS" << std::endl; else std::cout << "FAIL" << std::endl;
}

int main(int argc, char** argv) {
    try {
        Options opt;
        parseArgs(argc, argv, opt);
        std::cout << "Model: " << opt.model << " align_corners=" << (opt.align_corners?"True":"False") << std::endl;

        cv::Mat img1 = cv::imread(opt.img1, cv::IMREAD_GRAYSCALE);
        cv::Mat img2 = cv::imread(opt.img2, cv::IMREAD_GRAYSCALE);
        if (img1.empty() || img2.empty()) throw std::runtime_error("failed to read images");
        cv::Mat img1f, img2f;
        img1.convertTo(img1f, CV_32F, 1.0/255.0);
        img2.convertTo(img2f, CV_32F, 1.0/255.0);

        auto pts1 = detectFast(img1, opt.max_points, opt.border_remove, opt.fast_thresh);
        auto pts2 = detectFast(img2, opt.max_points, opt.border_remove, opt.fast_thresh);
        if (pts1.empty() || pts2.empty()) throw std::runtime_error("no keypoints after filtering");

        DescOnlyOnnxRunner runner(opt.model, opt.use_cuda, opt.align_corners, true);
        cv::Mat desc1, desc2;
        auto t0 = Clock::now();
        runner.run(img1f, pts1, desc1);
        auto t1 = Clock::now();
        runner.run(img2f, pts2, desc2);
        auto t2 = Clock::now();

        Matcher matcher(0.7f);
        std::vector<float> scores;
        auto matches = matcher.match(desc1, desc2, scores);
        auto t3 = Clock::now();

        std::cout << "Image1 points=" << pts1.size() << " Image2 points=" << pts2.size() << std::endl;
        std::cout << "Matches=" << matches.size() << std::endl;
        double infer1_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        double infer2_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
        double match_ms  = std::chrono::duration<double, std::milli>(t3 - t2).count();
        std::cout << "Timing (ms): infer1=" << infer1_ms << " infer2=" << infer2_ms << " match=" << match_ms << std::endl;

        compareWithRef(desc1, opt.ref_desc, opt.ref_kp); // 比对第一张图的描述子

        if (!opt.no_display) {
            cv::Mat img1c, img2c;
            cv::cvtColor(img1, img1c, cv::COLOR_GRAY2BGR);
            cv::cvtColor(img2, img2c, cv::COLOR_GRAY2BGR);
            for (const auto& m : matches) {
                cv::Scalar clr(0,255,0);
                cv::circle(img1c, pts1[m.queryIdx], 2, clr, -1, cv::LINE_AA);
                cv::circle(img2c, pts2[m.trainIdx], 2, clr, -1, cv::LINE_AA);
                cv::line(img1c, pts1[m.queryIdx], pts2[m.trainIdx], cv::Scalar(255,0,0),1,cv::LINE_AA);
            }
            cv::Mat canvas(img1c.rows, img1c.cols*2, CV_8UC3);
            img1c.copyTo(canvas(cv::Rect(0,0,img1c.cols,img1c.rows)));
            img2c.copyTo(canvas(cv::Rect(img1c.cols,0,img2c.cols,img2c.rows)));
            cv::imshow("matches", canvas);
            cv::waitKey(0);
        }
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return 1;
    }
    return 0;
}
