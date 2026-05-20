#pragma once

#include "core/types.h"
#include "core/config.h"
#include <atomic>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace qwen3 {

// TokenCallback: piece may be empty while the streaming detokenizer
// buffers a partial UTF-8 sequence. token_id is always present.
using TokenCallback = std::function<void(std::string_view token, int32_t token_id)>;

struct GenerateResult {
    std::string text;
    std::string thinking;
    int  tokens_generated{0};
    int  thinking_tokens{0};
    std::string finish_reason;  // "stop" | "length" | "cancelled" | "error"
    SpeedMetrics speed;
};

class Engine {
public:
    static Result<std::unique_ptr<Engine>> create(const RunConfig& config);
    ~Engine();

    Engine(const Engine&) = delete;
    Engine& operator=(const Engine&) = delete;
    Engine(Engine&&) noexcept;
    Engine& operator=(Engine&&) noexcept;

    Result<GenerateResult> generate(
        const std::vector<ChatMessage>& messages,
        const RunConfig& config,
        TokenCallback on_token = nullptr,
        std::atomic<bool>* cancel = nullptr
    );

private:
    Engine() = default;
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}
