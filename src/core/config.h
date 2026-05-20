#pragma once

#include <nlohmann/json.hpp>
#include <string>
#include <vector>
#include "core/types.h"

namespace qwen3 {

struct SamplingConfig {
    double temperature{0.7};
    double top_p{0.8};
    int    top_k{20};
    double min_p{0.0};
    int    seed{42};
};

struct RunConfig {
    std::string model_path_target;
    int  ctx_size_target{16384};
    int  max_tokens{2048};
    bool enable_thinking{true};
    std::vector<std::string> stop_sequences;
    SamplingConfig sampling;

    static Result<RunConfig> from_json(const std::string& s);
    static Result<RunConfig> from_file(const std::string& path);
    std::string to_json() const;
};

}
