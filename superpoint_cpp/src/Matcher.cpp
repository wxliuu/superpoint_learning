#include "Matcher.h"

Matcher::Matcher(float nn_thresh)
    : nn_thresh_(nn_thresh), matcher_(cv::NORM_L2, /*crossCheck=*/true) {}

std::vector<cv::DMatch> Matcher::match(const cv::Mat& desc1, const cv::Mat& desc2,
                                       std::vector<float>& out_scores) const {
    std::vector<cv::DMatch> matches;
    out_scores.clear();
    if (desc1.empty() || desc2.empty()) return matches;
    CV_Assert(desc1.rows == desc2.rows);

    // OpenCV BFMatcher expects descriptors as N x D
    cv::Mat desc1_t = desc1.t();
    cv::Mat desc2_t = desc2.t();

    matcher_.match(desc1_t, desc2_t, matches);

    // filter by nn_thresh_
    std::vector<cv::DMatch> filtered;
    filtered.reserve(matches.size());
    out_scores.reserve(matches.size());
    for (const auto& m : matches) {
        if (m.distance < nn_thresh_) {
            filtered.push_back(m);
            out_scores.push_back(m.distance);
        }
    }
    return filtered;
}
