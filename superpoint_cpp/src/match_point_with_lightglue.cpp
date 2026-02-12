#include <opencv2/opencv.hpp>

#include <algorithm>
#include <chrono>

#include "SuperPointOnnx.h"
#include "LightGlueOnnx.h"

using Clock = std::chrono::steady_clock;

static cv::Mat drawMatchesImage(const cv::Mat& img1_u8, const cv::Mat& img2_u8,
                                const std::vector<cv::Point2f>& pts1,
                                const std::vector<cv::Point2f>& pts2,
                                const std::vector<cv::DMatch>& matches,
                                const std::vector<float>& scores,
                                float score_max, int display_scale) {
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

    const float inv_score = (score_max > 1e-6f) ? (1.0f / score_max) : 1.0f;
    for (size_t k = 0; k < matches.size(); ++k) {
        int i1 = matches[k].queryIdx;
        int i2 = matches[k].trainIdx;
        const cv::Point2f& p1 = pts1[i1];
        const cv::Point2f& p2 = pts2[i2];
        float score = scores[k];
        int ci = std::clamp(static_cast<int>(std::floor(score * inv_score * 10.0f)), 0, 9);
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

static cv::Mat toGrayFloat(const cv::Mat& img_u8) {
    cv::Mat gray_f;
    img_u8.convertTo(gray_f, CV_32F, 1.0 / 255.0);
    return gray_f;
}

bool detectKeypoints(const cv::Mat& image, int max_keypoints, int fast_threshold, std::vector<cv::Point2f>& pts)
{
    bool nonmax = true;
    cv::Size win_size = cv::Size(21, 21);
    int max_level = 3;
    double err_thresh = 5.0;
    (void)win_size;
    (void)max_level;
    (void)err_thresh;

    std::vector<cv::KeyPoint> kps;
    kps.reserve(max_keypoints * 2);
    cv::FAST(image, kps, fast_threshold, nonmax, cv::FastFeatureDetector::TYPE_9_16);

    if (kps.empty()) {
        std::cerr << "未检测到角点，调整FAST阈值试试。\n";
        return false;
    }

    // 按响应排序并截断
    std::sort(kps.begin(), kps.end(), [](const cv::KeyPoint& a, const cv::KeyPoint& b) -> bool {
        return a.response > b.response;
    });
    if (static_cast<int>(kps.size()) > max_keypoints) {
        kps.resize(max_keypoints);
    }

    pts.reserve(kps.size());
    for (const auto& kp : kps) pts.push_back(kp.pt);

    return true;
}

int main(int argc, char** argv)
{
    cv::Mat img1_color = cv::imread("/root/dev/superpoint_learning/assets/image1a.png", cv::IMREAD_COLOR);
    cv::Mat img2_color = cv::imread("/root/dev/superpoint_learning/assets/image2a.png", cv::IMREAD_COLOR);
    if (img1_color.empty() || img2_color.empty()) {
        std::cerr << "读图失败: " << "/root/dev/superpoint_learning/assets/image1a.png" << " 或 "
                  << "/root/dev/superpoint_learning/assets/image2a.png" << "\n";
        return 2;
    }
    cv::Mat img1_gray, img2_gray;
    cv::cvtColor(img1_color, img1_gray, cv::COLOR_BGR2GRAY);
    cv::cvtColor(img2_color, img2_gray, cv::COLOR_BGR2GRAY);

    int max_keypoints = 20;
    int fast_threshold = 25;

    std::vector<cv::Point2f> pts1;
    if (!detectKeypoints(img1_gray, max_keypoints, fast_threshold, pts1)) {
        std::cerr << "未能检测到关键点。\n";
        return 3;
    }

    std::vector<cv::Point2f> pts2;
    if (!detectKeypoints(img2_gray, max_keypoints, fast_threshold, pts2)) {
        std::cerr << "未能检测到关键点。\n";
        return 4;
    }

    cv::Mat img1_f = toGrayFloat(img1_gray);
    cv::Mat img2_f = toGrayFloat(img2_gray);

    std::string sp_model = "/root/dev/superpoint_learning/superpoint_cpp/models/superpoint.onnx";
    int nms_dist = 4;
    float conf_thresh = 0.015f;
    float nn_thresh = 0.7f;
    int max_kpts = 0;
    int display_scale = 1;
    bool no_display = false;
    bool use_gpu_sp = true;
    bool descriptors_only = true;
    SuperPointOnnx sp(sp_model, nms_dist, conf_thresh, nn_thresh, max_kpts, use_gpu_sp, descriptors_only);
    std::cout << "[Info] SuperPoint desc-only mode enabled for FAST keypoints.\n";

    cv::Mat desc1, desc2;
    auto t0 = Clock::now();
    sp.extractDescriptors(img1_f, pts1, desc1);
    auto t1 = Clock::now();
    sp.extractDescriptors(img2_f, pts2, desc2);
    auto t2 = Clock::now();

    // std::string lg_model = "/root/dev/DL/superpoint_cpp/models/superpoint_lightglue.onnx";
    std::string lg_model = "/root/dev/superpoint_learning/superpoint_cpp/models/superpoint_lightglue.trt.onnx";
    bool use_gpu_lg = true;
    // 若你的 LightGlue 导出版本使用其他归一化方式，请调整此处枚举。
    LightGlueOnnx lightglue(lg_model, max_keypoints, use_gpu_lg,
                            LightGlueOnnx::KeypointNorm::kZeroOne, 0.0f);

    std::vector<cv::DMatch> matches;
    std::vector<float> scores;
    lightglue.match(pts1, desc1, pts2, desc2, img1_gray.size(), img2_gray.size(), matches, scores);
    auto t3 = Clock::now();

    // compute mean scores
    float mean_score = 0.0;
    for(auto score : scores)
    {
        mean_score += score;
    }
    mean_score /= scores.size();

    std::cout << "Detected points: img1=" << pts1.size()
              << ", img2=" << pts2.size() << std::endl;
    std::cout << "Matches = " << matches.size() << std::endl;
    std::cout << "mean score = " << mean_score << std::endl;

    float score_max = 1.0f;
    cv::Mat vis = drawMatchesImage(img1_gray, img2_gray, pts1, pts2, matches, scores,
                                   score_max, display_scale);

    auto t4 = Clock::now();

    double infer1_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    double infer2_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
    double match_ms  = std::chrono::duration<double, std::milli>(t3 - t2).count();
    double total_ms  = std::chrono::duration<double, std::milli>(t4 - t0).count();
    std::cout << "Timing (ms): infer1=" << infer1_ms
              << ", infer2=" << infer2_ms
              << ", match="  << match_ms
              << ", total="  << total_ms << std::endl;

    if (!no_display) {
        cv::imshow("Matches", vis);
        cv::waitKey(0);
    }

    return 0;
}
