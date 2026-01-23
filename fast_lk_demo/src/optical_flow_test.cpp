#include <opencv2/opencv.hpp>

int main(int argc, char** argv) 
{
    cv::Mat img1_color = cv::imread("/root/dev/superpoint_learning/assets/image1a.png", cv::IMREAD_COLOR);
    cv::Mat img2_color = cv::imread("/root/dev/superpoint_learning/assets/image2a.png", cv::IMREAD_COLOR);
    if (img1_color.empty() || img2_color.empty()) {
        std::cerr << "读图失败: " << "/root/dev/superpoint_learning/assets/image1a.png" << " 或 " << "/root/dev/superpoint_learning/assets/image2a.png" << "\n";
        return 2;
    }
    cv::Mat img1_gray, img2_gray;
    cv::cvtColor(img1_color, img1_gray, cv::COLOR_BGR2GRAY);
    cv::cvtColor(img2_color, img2_gray, cv::COLOR_BGR2GRAY);

    int max_keypoints = 10;
    int fast_threshold = 25;
    bool nonmax = true;
    cv::Size win_size = cv::Size(21, 21);
    int max_level = 3;
    double err_thresh = 5.0;

    std::vector<cv::KeyPoint> kps;
    kps.reserve(max_keypoints * 2);
    cv::FAST(img1_gray, kps, fast_threshold, nonmax, cv::FastFeatureDetector::TYPE_9_16);

    if (kps.empty()) {
        std::cerr << "未检测到角点，调整FAST阈值试试。\n";
        return 3;
    }

    // 按响应排序并截断
    std::sort(kps.begin(), kps.end(), [](const cv::KeyPoint& a, const cv::KeyPoint& b) -> bool {
        return a.response > b.response;
    });
    if (static_cast<int>(kps.size()) > max_keypoints) {
        kps.resize(max_keypoints);
    }

    std::vector<cv::Point2f> pts1; pts1.reserve(kps.size());
    for (const auto& kp : kps) pts1.push_back(kp.pt);

    std::vector<cv::Point2f> pts2(pts1.size());
    std::vector<uchar> status(pts1.size());
    std::vector<float> err(pts1.size());

    cv::calcOpticalFlowPyrLK(img1_gray, img2_gray, pts1, pts2, status, err, win_size, max_level);

    const int width = img2_gray.cols;
    const int height = img2_gray.rows;
    auto inside = [&](const cv::Point2f& p) {
        return p.x >= 0 && p.y >= 0 && p.x < width && p.y < height;
    };

    std::vector<cv::Point2f> pts1_valid, pts2_valid;
    pts1_valid.reserve(pts1.size());
    pts2_valid.reserve(pts1.size());

    for (size_t i = 0; i < pts1.size(); ++i) {
        if (status[i] && err[i] <= err_thresh && inside(pts2[i])) {
            pts1_valid.push_back(pts1[i]);
            pts2_valid.push_back(pts2[i]);
        }
    }

    const int detected_kp = static_cast<int>(pts1.size());
    const int valid_tracks = static_cast<int>(pts2_valid.size());

    // 输出统计
    std::cout << "detected_kp: " << detected_kp << " valid_tracks: " << valid_tracks << "\n";

    cv::Mat vis = img2_color.clone();
    for (size_t i = 0; i < pts2_valid.size(); ++i) {
        cv::circle(vis, pts2_valid[i], 3, cv::Scalar(0, 255, 0), -1, cv::LINE_AA);
        cv::line(vis, pts1_valid[i], pts2_valid[i], cv::Scalar(0, 255, 0), 1, cv::LINE_AA);
    }

    std::ostringstream os;
    os << "kp:" << detected_kp << " tracks:" << valid_tracks;
    cv::putText(vis, os.str(), cv::Point(10, 30), cv::FONT_HERSHEY_SIMPLEX, 0.8,
                cv::Scalar(0, 255, 0), 2, cv::LINE_AA);


    cv::imshow("FAST+LK Matches", vis);

    // 两幅图像水平拼接，然后画出连线
    // cv::cvtColor(result_img, result_img, cv::COLOR_GRAY2BGR);

    cv::Mat concat;
    cv::hconcat(img1_color, img2_color, concat);
    for (size_t i = 0; i < pts2_valid.size(); ++i) {
        cv::circle(concat, pts1_valid[i], 3, cv::Scalar(0, 255, 0), -1, cv::LINE_AA);
        cv::circle(concat, pts2_valid[i] + cv::Point2f(img1_color.cols, 0), 3, cv::Scalar(0, 255, 0), -1, cv::LINE_AA);
        cv::line(concat, pts1_valid[i], pts2_valid[i] + cv::Point2f(img1_color.cols, 0), cv::Scalar(0, 255, 0), 1, cv::LINE_AA);
        cv::Point2f p_prime(pts2_valid[i].x + img1_color.cols, pts1_valid[i].y);
        cv::line(concat, pts1_valid[i], p_prime, cv::Scalar(0, 255, 255), 1, cv::LINE_AA);
    }
    cv::imshow("Concatenated", concat);


    // 使用GoodFeaturesToTrack + LK光流进行对比测试
    {
        cv::Mat img0 = img1_gray.clone();
        cv::Mat img1 = img2_gray.clone();
        std::vector<cv::Point2f> prevPts, nextPts;
        cv::goodFeaturesToTrack(img0, prevPts, 100, 0.01, 10);
        std::vector<uchar> status;
        std::vector<float> err;
        cv::calcOpticalFlowPyrLK(img0, img1, prevPts, nextPts, status, err, cv::Size(21, 21), 3);

        // 可视化结果
        for (size_t i = 0; i < prevPts.size(); i++) {
            if (status[i]) {
                // cv::line(img0, prevPts[i], nextPts[i], cv::Scalar(0, 255, 0), 2);
                cv::line(img1, prevPts[i], nextPts[i], cv::Scalar(0, 255, 0), 2);
                cv::circle(img1, nextPts[i], 5, cv::Scalar(0, 0, 255), -1);
            }
        }

        // 显示结果
        // cv::imshow("1 Optical Flow", img0);
        cv::imshow("2 Optical Flow", img1);
        // cv::waitKey(1);
    }

    cv::waitKey(0);

    return 0;
}