#include <opencv2/opencv.hpp>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <vector>

namespace fs = std::filesystem;

struct DetectorParams {
    int fast_threshold = 25;
    bool nonmax = true;
    int max_keypoints = 300;
    int fast_type = cv::FastFeatureDetector::TYPE_9_16;
};

struct OpticalFlowParams {
    cv::Size win_size = cv::Size(25, 25);
    int max_level = 3;
    cv::TermCriteria termcrit = cv::TermCriteria(cv::TermCriteria::COUNT + cv::TermCriteria::EPS, 30, 0.01);
    double err_thresh = 5.0;
};

struct Options {
    // 默认从工程上级目录的assets读取；若不存在将自动回退到本目录下的assets
    std::string img1_path;
    std::string img2_path;
    std::string output_path = "output/fast_lk_matches.png";
    std::string stats_path = "output/track_stats.txt";
    bool show = false;
    DetectorParams det;
    OpticalFlowParams flow;
};

static void print_usage(const char* prog) {
    std::cout << "用法: " << prog << " [选项]\n"
              << "  --fast-th <int>        FAST阈值 (默认25)\n"
              << "  --max-kp <int>        最大角点数量 (默认300)\n"
              << "  --fast-type <int>     FAST类型 5=TYPE_5_8, 7=TYPE_7_12, 9=TYPE_9_16 (默认9)\n"
              << "  --win <int>           LK窗口尺寸(正方形) (默认25)\n"
              << "  --levels <int>        金字塔层数 (默认3)\n"
              << "  --iter <int>          LK最大迭代次数 (默认30)\n"
              << "  --eps <double>        LK终止条件epsilon (默认0.01)\n"
              << "  --err-th <double>     跟踪误差阈值像素 (默认5.0)\n"
              << "  --show                显示窗口 (默认关闭)\n"
              << "  --output <path>       结果图像输出路径 (默认output/fast_lk_matches.png)\n"
              << "  --stats <path>        跟踪统计文件路径 (默认output/track_stats.txt)\n"
              << "  --img1 <path>         首帧图像路径\n"
              << "  --img2 <path>         次帧图像路径\n"
              << "  -h, --help            显示本帮助\n";
}

bool parse_args(int argc, char** argv, Options& opt, bool& show_help) {
    int i = 1;
    while (i < argc) {
        std::string arg = argv[i];
        auto need_value = [&](const std::string& name) -> bool {
            if (i + 1 >= argc) {
                std::cerr << "缺少参数值: " << name << "\n";
                return false;
            }
            return true;
        };
        auto to_int = [&](const std::string& val, const std::string& name, int& dst) -> bool {
            try {
                dst = std::stoi(val);
            } catch (...) {
                std::cerr << "非法整数参数: " << name << "\n";
                return false;
            }
            return true;
        };
        auto to_double = [&](const std::string& val, const std::string& name, double& dst) -> bool {
            try {
                dst = std::stod(val);
            } catch (...) {
                std::cerr << "非法浮点参数: " << name << "\n";
                return false;
            }
            return true;
        };

        if (arg == "--fast-th") {
            if (!need_value(arg)) return false;
            if (!to_int(argv[++i], arg, opt.det.fast_threshold)) return false;
        } else if (arg == "--max-kp") {
            if (!need_value(arg)) return false;
            if (!to_int(argv[++i], arg, opt.det.max_keypoints)) return false;
        } else if (arg == "--fast-type") {
            if (!need_value(arg)) return false;
            int t;
            if (!to_int(argv[++i], arg, t)) return false;
            if (t == 5) opt.det.fast_type = cv::FastFeatureDetector::TYPE_5_8;
            else if (t == 7) opt.det.fast_type = cv::FastFeatureDetector::TYPE_7_12;
            else opt.det.fast_type = cv::FastFeatureDetector::TYPE_9_16;
        } else if (arg == "--win") {
            if (!need_value(arg)) return false;
            int w;
            if (!to_int(argv[++i], arg, w)) return false;
            opt.flow.win_size = cv::Size(w, w);
        } else if (arg == "--levels") {
            if (!need_value(arg)) return false;
            if (!to_int(argv[++i], arg, opt.flow.max_level)) return false;
        } else if (arg == "--iter") {
            if (!need_value(arg)) return false;
            if (!to_int(argv[++i], arg, opt.flow.termcrit.maxCount)) return false;
        } else if (arg == "--eps") {
            if (!need_value(arg)) return false;
            if (!to_double(argv[++i], arg, opt.flow.termcrit.epsilon)) return false;
        } else if (arg == "--err-th") {
            if (!need_value(arg)) return false;
            if (!to_double(argv[++i], arg, opt.flow.err_thresh)) return false;
        } else if (arg == "--show") {
            opt.show = true;
        } else if (arg == "--output") {
            if (!need_value(arg)) return false;
            opt.output_path = argv[++i];
        } else if (arg == "--stats") {
            if (!need_value(arg)) return false;
            opt.stats_path = argv[++i];
        } else if (arg == "--img1") {
            if (!need_value(arg)) return false;
            opt.img1_path = argv[++i];
        } else if (arg == "--img2") {
            if (!need_value(arg)) return false;
            opt.img2_path = argv[++i];
        } else if (arg == "-h" || arg == "--help") {
            print_usage(argv[0]);
            show_help = true;
            return true;
        } else {
            std::cerr << "未知选项: " << arg << "\n";
            print_usage(argv[0]);
            return false;
        }
        ++i;
    }
    return true;
}

static bool validate_options(Options& opt) {
    bool ok = true;
    auto clamp_positive = [&](int& v, int def, const char* name, bool allow_zero = false) {
        if (allow_zero ? v < 0 : v <= 0) {
            std::cerr << name << " 非法，重置为 " << def << "\n";
            v = def;
            ok = false;
        }
    };
    clamp_positive(opt.det.fast_threshold, 25, "fast-th");
    clamp_positive(opt.det.max_keypoints, 300, "max-kp");
    clamp_positive(opt.flow.win_size.width, 25, "win");
    opt.flow.win_size.height = opt.flow.win_size.width;
    clamp_positive(opt.flow.max_level, 3, "levels", true);
    clamp_positive(opt.flow.termcrit.maxCount, 30, "iter");
    if (opt.flow.termcrit.epsilon <= 0) {
        std::cerr << "eps 非法，重置为 0.01\n";
        opt.flow.termcrit.epsilon = 0.01;
        ok = false;
    }
    if (opt.flow.err_thresh <= 0) {
        std::cerr << "err-th 非法，重置为 5.0\n";
        opt.flow.err_thresh = 5.0;
        ok = false;
    }
    return ok;
}

int main(int argc, char** argv) {
    Options opt;
    bool show_help = false;
    if (!parse_args(argc, argv, opt, show_help)) {
        return 1;
    }
    if (show_help) return 0;

    validate_options(opt);

    fs::path exe_dir = fs::weakly_canonical(fs::path(argv[0])).parent_path(); // .../fast_lk_demo/build
    fs::path project_root = exe_dir.parent_path();                            // .../fast_lk_demo
    fs::path repo_root = project_root.parent_path();                          // 仓库根目录

    auto select_path = [&](const std::string& user, const std::string& filename) -> std::string {
        std::vector<fs::path> candidates;
        if (!user.empty()) candidates.emplace_back(user);
        candidates.emplace_back(repo_root / "assets" / filename);
        candidates.emplace_back(project_root / "assets" / filename);
        candidates.emplace_back(fs::current_path() / "assets" / filename);
        for (const auto& p : candidates) {
            if (!p.empty() && fs::exists(p)) return p.string();
        }
        // 若均不存在，返回用户提供或仓库缺省路径用于报错
        return candidates.front().string();
    };

    opt.img1_path = select_path(opt.img1_path, "image1a.png");
    opt.img2_path = select_path(opt.img2_path, "image2a.png");

    cv::Mat img1_color = cv::imread(opt.img1_path, cv::IMREAD_COLOR);
    cv::Mat img2_color = cv::imread(opt.img2_path, cv::IMREAD_COLOR);
    if (img1_color.empty() || img2_color.empty()) {
        std::cerr << "读图失败: " << opt.img1_path << " 或 " << opt.img2_path << "\n";
        return 2;
    }
    cv::Mat img1_gray, img2_gray;
    cv::cvtColor(img1_color, img1_gray, cv::COLOR_BGR2GRAY);
    cv::cvtColor(img2_color, img2_gray, cv::COLOR_BGR2GRAY);

    std::vector<cv::KeyPoint> kps;
    kps.reserve(opt.det.max_keypoints * 2);
    cv::FAST(img1_gray, kps, opt.det.fast_threshold, opt.det.nonmax, opt.det.fast_type);

    if (kps.empty()) {
        std::cerr << "未检测到角点，调整FAST阈值试试。\n";
        return 3;
    }

    // 按响应排序并截断
    std::sort(kps.begin(), kps.end(), [](const cv::KeyPoint& a, const cv::KeyPoint& b) {
        return a.response > b.response;
    });
    if (static_cast<int>(kps.size()) > opt.det.max_keypoints) {
        kps.resize(opt.det.max_keypoints);
    }

    std::vector<cv::Point2f> pts1; pts1.reserve(kps.size());
    for (const auto& kp : kps) pts1.push_back(kp.pt);

    std::vector<cv::Point2f> pts2(pts1.size());
    std::vector<uchar> status(pts1.size());
    std::vector<float> err(pts1.size());

    cv::calcOpticalFlowPyrLK(img1_gray, img2_gray, pts1, pts2, status, err,
                             opt.flow.win_size, opt.flow.max_level, opt.flow.termcrit, 0);

    const int width = img2_gray.cols;
    const int height = img2_gray.rows;
    auto inside = [&](const cv::Point2f& p) {
        return p.x >= 0 && p.y >= 0 && p.x < width && p.y < height;
    };

    std::vector<cv::Point2f> pts1_valid, pts2_valid;
    pts1_valid.reserve(pts1.size());
    pts2_valid.reserve(pts1.size());

    for (size_t i = 0; i < pts1.size(); ++i) {
        if (status[i] && err[i] <= opt.flow.err_thresh && inside(pts2[i])) {
            pts1_valid.push_back(pts1[i]);
            pts2_valid.push_back(pts2[i]);
        }
    }

    const int detected_kp = static_cast<int>(pts1.size());
    const int valid_tracks = static_cast<int>(pts2_valid.size());

    cv::Mat vis = img2_color.clone();
    for (size_t i = 0; i < pts2_valid.size(); ++i) {
        cv::circle(vis, pts2_valid[i], 3, cv::Scalar(0, 255, 0), -1, cv::LINE_AA);
        cv::line(vis, pts1_valid[i], pts2_valid[i], cv::Scalar(0, 255, 0), 1, cv::LINE_AA);
    }
    std::ostringstream os;
    os << "kp:" << detected_kp << " tracks:" << valid_tracks;
    cv::putText(vis, os.str(), cv::Point(10, 30), cv::FONT_HERSHEY_SIMPLEX, 0.8,
                cv::Scalar(0, 255, 0), 2, cv::LINE_AA);

    fs::path out_path(opt.output_path);
    if (out_path.has_parent_path() && !out_path.parent_path().empty()) {
        fs::create_directories(out_path.parent_path());
    }
    if (!cv::imwrite(out_path.string(), vis)) {
        std::cerr << "保存结果失败: " << out_path << "\n";
        return 4;
    }

    // 输出统计
    std::cout << "detected_kp " << detected_kp << "\n";
    std::cout << "valid_tracks " << valid_tracks << "\n";
    std::cout << "output_path " << out_path.string() << "\n";

    if (!opt.stats_path.empty()) {
        fs::path stats_path(opt.stats_path);
        if (stats_path.has_parent_path() && !stats_path.parent_path().empty()) {
            fs::create_directories(stats_path.parent_path());
        }
        std::ofstream ofs(stats_path);
        if (ofs) {
            ofs << "detected_kp " << detected_kp << "\n";
            ofs << "valid_tracks " << valid_tracks << "\n";
            ofs << "output_path " << out_path.string() << "\n";
        }
    }

    if (opt.show) {
        cv::imshow("FAST+LK Matches", vis);
        cv::waitKey(0);
    }

    if (valid_tracks == 0) {
        std::cerr << "无有效跟踪，建议调低FAST阈值或放宽err_thresh。\n";
        return 5;
    }

    return 0;
}
