#pragma once
#include <opencv2/opencv.hpp>
#include <vector>

class Matcher {
public:
    explicit Matcher(float nn_thresh);

    // Return matches (mutual via crossCheck=true) and per-match distances.
    std::vector<cv::DMatch> match(const cv::Mat& desc1, const cv::Mat& desc2,
                                  std::vector<float>& out_scores) const;

private:
    float nn_thresh_;
    cv::BFMatcher matcher_;
};
