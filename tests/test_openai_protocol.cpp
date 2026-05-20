#include <catch2/catch_test_macros.hpp>
#include <nlohmann/json.hpp>
#include "server/openai_protocol.h"

using namespace qwen3::openai;
using nlohmann::json;

TEST_CASE("parse valid chat request", "[openai]") {
    auto r = parse_chat_request(R"({
        "model": "qwen3-4b",
        "messages": [{"role":"user","content":"hi"}],
        "stream": true,
        "max_tokens": 50,
        "temperature": 0.0
    })");
    REQUIRE(r.ok());
    REQUIRE(r.req.stream == true);
    REQUIRE(r.req.messages.size() == 1);
    REQUIRE(r.req.messages[0].role == "user");
    REQUIRE(r.req.max_tokens == 50);
    REQUIRE(r.req.temperature == 0.0);
}

TEST_CASE("reject missing messages", "[openai]") {
    auto r = parse_chat_request(R"({"model":"qwen3-4b"})");
    REQUIRE_FALSE(r.ok());
    REQUIRE(r.error_param == "messages");
    REQUIRE(r.error_type == "invalid_request_error");
}

TEST_CASE("reject n > 1", "[openai]") {
    auto r = parse_chat_request(R"({
        "model": "qwen3-4b",
        "messages": [{"role":"user","content":"hi"}],
        "n": 2
    })");
    REQUIRE_FALSE(r.ok());
    REQUIRE(r.error_param == "n");
}

TEST_CASE("reject tools field", "[openai]") {
    auto r = parse_chat_request(R"({
        "model":"qwen3-4b",
        "messages":[{"role":"user","content":"hi"}],
        "tools":[{"type":"function","function":{"name":"x"}}]
    })");
    REQUIRE_FALSE(r.ok());
    REQUIRE(r.error_param == "tools");
}

TEST_CASE("reject image content parts", "[openai]") {
    auto r = parse_chat_request(R"({
        "model":"qwen3-4b",
        "messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"x"}}]}]
    })");
    REQUIRE_FALSE(r.ok());
    REQUIRE(r.error_param == "messages");
}

TEST_CASE("accept stop as string and as array", "[openai]") {
    auto r1 = parse_chat_request(R"({"model":"x","messages":[{"role":"user","content":"hi"}],"stop":"END"})");
    REQUIRE(r1.ok());
    REQUIRE(r1.req.stop.size() == 1);
    REQUIRE(r1.req.stop[0] == "END");

    auto r2 = parse_chat_request(R"({"model":"x","messages":[{"role":"user","content":"hi"}],"stop":["A","B","C","D"]})");
    REQUIRE(r2.ok());
    REQUIRE(r2.req.stop.size() == 4);

    auto r3 = parse_chat_request(R"({"model":"x","messages":[{"role":"user","content":"hi"}],"stop":["A","B","C","D","E"]})");
    REQUIRE_FALSE(r3.ok());
}

TEST_CASE("accept thinking/top_k/min_p extensions", "[openai]") {
    auto r = parse_chat_request(R"({
        "model":"x","messages":[{"role":"user","content":"hi"}],
        "thinking": true, "top_k": 40, "min_p": 0.05
    })");
    REQUIRE(r.ok());
    REQUIRE(r.req.thinking == true);
    REQUIRE(r.req.top_k == 40);
    REQUIRE(r.req.min_p == 0.05);
}

TEST_CASE("build_stream_chunk includes role+empty content on first chunk", "[openai][response]") {
    auto s = build_stream_chunk("chatcmpl-1", "qwen3-4b", 1700000000, "", "", "");
    auto j = json::parse(s);
    REQUIRE(j["object"] == "chat.completion.chunk");
    REQUIRE(j["choices"][0]["delta"]["role"] == "assistant");
    REQUIRE(j["choices"][0]["finish_reason"].is_null());
}

TEST_CASE("build_stream_chunk has delta.content for mid stream", "[openai][response]") {
    auto s = build_stream_chunk("chatcmpl-1", "qwen3-4b", 1700000000, "Hello", "", "");
    auto j = json::parse(s);
    REQUIRE(j["choices"][0]["delta"]["content"] == "Hello");
    REQUIRE_FALSE(j["choices"][0]["delta"].contains("role"));
}

TEST_CASE("build_stream_chunk finish_reason terminal", "[openai][response]") {
    auto s = build_stream_chunk("chatcmpl-1", "qwen3-4b", 1700000000, "", "", "stop");
    auto j = json::parse(s);
    REQUIRE(j["choices"][0]["finish_reason"] == "stop");
}

TEST_CASE("build_stream_chunk emits reasoning_content when present", "[openai][response]") {
    auto s = build_stream_chunk("c", "qwen3-4b", 0, "", "thinking...", "");
    auto j = json::parse(s);
    REQUIRE(j["choices"][0]["delta"]["reasoning_content"] == "thinking...");
    REQUIRE_FALSE(j["choices"][0]["delta"].contains("content"));
}

TEST_CASE("build_full_response shape", "[openai][response]") {
    auto s = build_full_response("c-1", "qwen3-4b", 1700000000, "Hello!", "", "stop", 5, 3);
    auto j = json::parse(s);
    REQUIRE(j["object"] == "chat.completion");
    REQUIRE(j["choices"][0]["message"]["role"] == "assistant");
    REQUIRE(j["choices"][0]["message"]["content"] == "Hello!");
    REQUIRE(j["choices"][0]["finish_reason"] == "stop");
    REQUIRE(j["usage"]["prompt_tokens"] == 5);
    REQUIRE(j["usage"]["completion_tokens"] == 3);
    REQUIRE(j["usage"]["total_tokens"] == 8);
}

TEST_CASE("build_error envelope", "[openai][response]") {
    auto s = build_error(400, "invalid_request_error", "messages", "missing");
    auto j = json::parse(s);
    REQUIRE(j["error"]["type"] == "invalid_request_error");
    REQUIRE(j["error"]["param"] == "messages");
    REQUIRE(j["error"]["message"] == "missing");
}
