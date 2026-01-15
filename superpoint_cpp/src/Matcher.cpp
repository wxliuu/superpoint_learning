#include "Matcher.h"
#include <algorithm>
#include <cmath>
#include <limits>

std::vector<cv::DMatch> Matcher::match(const cv::Mat& desc1, const cv::Mat& desc2,
                                       std::vector<float>& out_scores) const {
    std::vector<cv::DMatch> matches;
    out_scores.clear();

    if (desc1.empty() || desc2.empty()) return matches;
    CV_Assert(desc1.rows == desc2.rows);
    const int d = desc1.rows;
    (void)d;
    const int n1 = desc1.cols;
    const int n2 = desc2.cols;
    if (n1 == 0 || n2 == 0) return matches;

    // Compute similarity matrix S = desc1^T * desc2  (n1 x n2)
    cv::Mat sim = desc1.t() * desc2; // CV_32F

    std::vector<int> idx12(n1, -1);
    std::vector<float> dist12(n1, std::numeric_limits<float>::max());
    for (int i = 0; i < n1; ++i) {
        const float* srow = sim.ptr<float>(i);
        float best = std::numeric_limits<float>::max();
        int bestj = -1;
        for (int j = 0; j < n2; ++j) {
            float dot = std::max(-1.0f, std::min(1.0f, srow[j]));
            float dist = std::sqrt(std::max(0.0f, 2.0f - 2.0f * dot));
            if (dist < best) {
                best = dist;
                bestj = j;
            }
        }
        idx12[i] = bestj;
        dist12[i] = best;
    }

    std::vector<int> idx21(n2, -1);
    for (int j = 0; j < n2; ++j) {
        float best = std::numeric_limits<float>::max();
        int besti = -1;
        for (int i = 0; i < n1; ++i) {
            float dot = std::max(-1.0f, std::min(1.0f, sim.at<float>(i, j)));
            float dist = std::sqrt(std::max(0.0f, 2.0f - 2.0f * dot));
            if (dist < best) {
                best = dist;
                besti = i;
            }
        }
        idx21[j] = besti;
    }

    for (int i = 0; i < n1; ++i) {
        int j = idx12[i];
        if (j < 0) continue;
        if (idx21[j] != i) continue; // mutual check
        float dist = dist12[i];
        if (dist >= nn_thresh_) continue;
        cv::DMatch m;
        m.queryIdx = i;
        m.trainIdx = j;
        m.distance = dist; // store distance as in python
        matches.push_back(m);
        out_scores.push_back(dist);
    }
    return matches;
}
