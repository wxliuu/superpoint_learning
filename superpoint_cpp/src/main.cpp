#include "SuperPointOnnx.h"
#include "Matcher.h"
#include <opencv2/opencv.hpp>
#include <chrono>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <sstream>

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

struct Options {
    std::string img1;
    std::string img2;
    std::string model = "models/superpoint_fixed480x640.onnx";
    int H = 480;
    int W = 640;
    int nms_dist = 4;
    float conf_thresh = 0.015f;
    float nn_thresh = 0.7f;
    int max_kpts = 800;
    int display_scale = 2;
    bool no_display = false;
};

static void printUsage(const char* prog) {
    std::cout << "Usage: " << prog << " --img1 <path> --img2 <path> [options]\n"
              << "Options:\n"
              << "  --model <path>           ONNX model path (default models/superpoint_fixed480x640.onnx)\n"
              << "  --H <int>                resize height (default: 480)\n"
              << "  --W <int>                resize width (default: 640)\n"
              << "  --nms_dist <int>         NMS distance (default 4)\n"
              << "  --conf_thresh <float>    confidence threshold (default 0.015)\n"
              << "  --nn_thresh <float>      descriptor NN threshold (default 0.7)\n"
              << "  --max_kpts <int>         max keypoints per image (0=unlimited, default 800, recommended 600-800)\n"
              << "  --display_scale <int>    visualization scale (default 2)\n"
              << "  --no_display             skip imshow (still saves result)\n";
}

static bool parseArgs(int argc, char** argv, Options& opt) {
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto require_val = [&](const std::string& name) -> const char* {
            if (i + 1 >= argc) {
                std::cerr << "Missing value for " << name << "\n";
                return nullptr;
            }
            return argv[++i];
        };
        if (a == "--img1") opt.img1 = require_val(a);
        else if (a == "--img2") opt.img2 = require_val(a);
        else if (a == "--model") opt.model = require_val(a);
        else if (a == "--H") opt.H = std::stoi(require_val(a));
        else if (a == "--W") opt.W = std::stoi(require_val(a));
        else if (a == "--nms_dist") opt.nms_dist = std::stoi(require_val(a));
        else if (a == "--conf_thresh") opt.conf_thresh = std::stof(require_val(a));
        else if (a == "--nn_thresh") opt.nn_thresh = std::stof(require_val(a));
        else if (a == "--max_kpts") opt.max_kpts = std::stoi(require_val(a));
        else if (a == "--display_scale") opt.display_scale = std::stoi(require_val(a));
        else if (a == "--no_display") opt.no_display = true;
        else {
            std::cerr << "Unknown argument: " << a << "\n";
            return false;
        }
    }
    if (opt.img1.empty() || opt.img2.empty()) return false;
    return true;
}

static cv::Mat toGrayFloat(const cv::Mat& img_u8) {
    cv::Mat gray_f;
    img_u8.convertTo(gray_f, CV_32F, 1.0 / 255.0);
    return gray_f;
}

static cv::Mat drawMatchesImage(const cv::Mat& img1_u8, const cv::Mat& img2_u8,
                                const SuperPointOnnx::Result& r1,
                                const SuperPointOnnx::Result& r2,
                                const std::vector<cv::DMatch>& matches,
                                const std::vector<float>& scores,
                                float nn_thresh, int display_scale) {
    cv::Mat left, right;
    cv::cvtColor(img1_u8, left, cv::COLOR_GRAY2BGR);
    cv::cvtColor(img2_u8, right, cv::COLOR_GRAY2BGR);

    int H = std::max(left.rows, right.rows);
    int W = left.cols + right.cols;
    cv::Mat canvas(H, W, CV_8UC3, cv::Scalar::all(0));
    left.copyTo(canvas(cv::Rect(0, 0, left.cols, left.rows)));
    right.copyTo(canvas(cv::Rect(left.cols, 0, right.cols, right.rows)));

    static const float myjet[10][3] = {
        {0.0f, 0.0f, 0.5f},
        {0.0f, 0.0f, 0.99910873f},
        {0.0f, 0.37843137f, 1.0f},
        {0.0f, 0.83333333f, 1.0f},
        {0.30044276f, 1.0f, 0.66729918f},
        {0.66729918f, 1.0f, 0.30044276f},
        {1.0f, 0.90123457f, 0.0f},
        {1.0f, 0.48002905f, 0.0f},
        {0.99910873f, 0.07334786f, 0.0f},
        {0.5f, 0.0f, 0.0f}
    };

    for (size_t k = 0; k < matches.size(); ++k) {
        int i1 = matches[k].queryIdx;
        int i2 = matches[k].trainIdx;
        const cv::Point2f& p1 = r1.points[i1];
        const cv::Point2f& p2 = r2.points[i2];
        float score = scores[k];
        int ci = std::clamp(static_cast<int>(std::floor((score / nn_thresh) * 10.0f)), 0, 9);
        cv::Scalar clr(myjet[ci][2] * 255.f, myjet[ci][1] * 255.f, myjet[ci][0] * 255.f);

        cv::Point pt1(cvRound(p1.x), cvRound(p1.y));
        cv::Point pt2(cvRound(p2.x + left.cols), cvRound(p2.y));
        cv::line(canvas, pt1, pt2, clr, 1, cv::LINE_AA);
        cv::circle(canvas, pt1, 2, clr, -1, cv::LINE_AA);
        cv::circle(canvas, pt2, 2, clr, -1, cv::LINE_AA);
    }

    if (display_scale != 1) {
        cv::Mat scaled;
        cv::resize(canvas, scaled, cv::Size(canvas.cols * display_scale, canvas.rows * display_scale));
        return scaled;
    }
    return canvas;
}

int main(int argc, char** argv) {
    Options opt;
    if (!parseArgs(argc, argv, opt)) {
        printUsage(argv[0]);
        return 1;
    }

    fs::path exe_dir = fs::weakly_canonical(fs::path(argv[0])).parent_path();
    fs::path project_root = exe_dir.parent_path(); // executable is in build/

    cv::Mat img1_u8 = cv::imread(opt.img1, cv::IMREAD_GRAYSCALE);
    cv::Mat img2_u8 = cv::imread(opt.img2, cv::IMREAD_GRAYSCALE);
    if (img1_u8.empty() || img2_u8.empty()) {
        std::cerr << "Failed to read input images" << std::endl;
        return 1;
    }

    if (opt.H != 480 || opt.W != 640) {
        std::cout << "Warning: forcing input size to 480x640 to match fixed ONNX model." << std::endl;
        opt.H = 480;
        opt.W = 640;
    }
    if (img1_u8.rows != opt.H || img1_u8.cols != opt.W) {
        cv::resize(img1_u8, img1_u8, cv::Size(opt.W, opt.H), 0, 0, cv::INTER_AREA);
    }
    if (img2_u8.rows != opt.H || img2_u8.cols != opt.W) {
        cv::resize(img2_u8, img2_u8, cv::Size(opt.W, opt.H), 0, 0, cv::INTER_AREA);
    }

    cv::Mat img1_f = toGrayFloat(img1_u8);
    cv::Mat img2_f = toGrayFloat(img2_u8);

    try {
        SuperPointOnnx sp(opt.model, opt.nms_dist, opt.conf_thresh, opt.nn_thresh, opt.max_kpts);

        auto t0 = Clock::now();
        auto res1 = sp.run(img1_f);
        auto t1 = Clock::now();
        auto res2 = sp.run(img2_f);
        auto t2 = Clock::now();

        Matcher matcher(opt.nn_thresh);
        std::vector<float> scores;
        auto matches = matcher.match(res1.descriptors, res2.descriptors, scores);
        auto t3 = Clock::now();

        std::cout << "Detected points: img1=" << res1.points.size()
                  << ", img2=" << res2.points.size() << std::endl;
        std::cout << "Matches (mutual NN & threshold) = " << matches.size() << std::endl;

        cv::Mat vis = drawMatchesImage(img1_u8, img2_u8, res1, res2, matches, scores,
                                       opt.nn_thresh, opt.display_scale);
        auto t4 = Clock::now();

        double infer1_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        double infer2_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
        double match_ms  = std::chrono::duration<double, std::milli>(t3 - t2).count();
        double total_ms  = std::chrono::duration<double, std::milli>(t4 - t0).count();
        std::cout << "Timing (ms): infer1=" << infer1_ms
                  << ", infer2=" << infer2_ms
                  << ", match="  << match_ms
                  << ", total="  << total_ms << std::endl;

        fs::path result_dir = project_root / "results";
        fs::create_directories(result_dir);
        auto now = std::chrono::system_clock::now();
        auto t = std::chrono::system_clock::to_time_t(now);
        std::stringstream ss;
        ss << std::put_time(std::localtime(&t), "%Y%m%d_%H%M%S");
        fs::path outfile = result_dir / ("match_" + ss.str() + ".png");
        cv::imwrite(outfile.string(), vis);
        std::cout << "Saved result to " << outfile << std::endl;

        if (!opt.no_display) {
            cv::imshow("SuperPoint Matches", vis);
            cv::waitKey(0);
        }
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return 1;
    }
    return 0;
}
