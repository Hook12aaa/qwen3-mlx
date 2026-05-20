#pragma once

#include <expected>
#include <string>
#include <cstdint>

namespace qwen3 {

// Error type for Result
struct Error {
    std::string message;
    int code{0};
};

// Result type — used in hot path instead of exceptions
template <typename T>
using Result = std::expected<T, Error>;

struct SpeedMetrics {
    double ttft_ms{0.0};
    double tokens_per_sec{0.0};
};

struct ChatMessage {
    std::string role;
    std::string content;
};

} // namespace qwen3
