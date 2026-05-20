#pragma once

#include <optional>
#include <string>
#include <vector>

namespace qwen3::openai {

struct Message {
    std::string role;
    std::string content;
};

struct ChatRequest {
    std::string model;
    std::vector<Message> messages;
    bool stream = false;
    int max_tokens = 2048;
    double temperature = 0.7;
    double top_p = 0.8;
    int top_k = 20;
    double min_p = 0.0;
    int seed = 42;
    std::vector<std::string> stop;
    bool thinking = false;
};

struct ParseResult {
    ChatRequest req;
    bool valid = false;
    std::string error_message;
    std::string error_type;     // "invalid_request_error" etc.
    std::string error_param;

    bool ok() const { return valid; }
};

ParseResult parse_chat_request(const std::string& body);

std::string build_stream_chunk(
    const std::string& id,
    const std::string& model,
    int64_t created,
    std::string_view delta_content,
    std::string_view delta_reasoning,
    const std::string& finish_reason);

std::string build_full_response(
    const std::string& id,
    const std::string& model,
    int64_t created,
    const std::string& content,
    const std::string& reasoning,
    const std::string& finish_reason,
    int prompt_tokens,
    int completion_tokens);

std::string build_error(int http_status, const std::string& type,
                        const std::string& param, const std::string& message);

}
