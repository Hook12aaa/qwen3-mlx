#include <catch2/catch_test_macros.hpp>

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "core/engine.h"

TEST_CASE("Engine::create rejects empty model path", "[engine][integration]") {
    qwen3::RunConfig cfg;
    auto e = qwen3::Engine::create(cfg);
    REQUIRE(!e);
}

TEST_CASE("Engine::create + generate (integration, requires QWEN3_4B_ST)",
          "[engine][integration]") {
    const char* st = std::getenv("QWEN3_4B_ST");
    if (!st) { SUCCEED("skipped"); return; }

    qwen3::RunConfig cfg;
    cfg.model_path_target = st;
    cfg.ctx_size_target = 4096;
    cfg.max_tokens = 64;
    cfg.enable_thinking = false;

    auto e = qwen3::Engine::create(cfg);
    REQUIRE(e);

    std::vector<qwen3::ChatMessage> msgs = {{"user", "Say hi."}};
    auto r = (*e)->generate(msgs, cfg);
    REQUIRE(r);
    REQUIRE(r->tokens_generated > 0);
    REQUIRE(!r->text.empty());

    INFO("Generated text: " << r->text);
    INFO("Tokens generated: " << r->tokens_generated);
    INFO("TTFT ms: " << r->speed.ttft_ms);
    INFO("Tokens/sec: " << r->speed.tokens_per_sec);
}

TEST_CASE("Engine output via callback contains no UTF-8 replacement chars", "[engine][utf8]") {
    const char* st = std::getenv("QWEN3_4B_ST");
    if (!st) { SUCCEED("skipped"); return; }

    qwen3::RunConfig cfg;
    cfg.model_path_target = st;
    cfg.ctx_size_target = 4096;
    cfg.max_tokens = 50;
    cfg.enable_thinking = false;
    cfg.sampling.temperature = 0.0;

    auto e = qwen3::Engine::create(cfg);
    REQUIRE(e);
    std::vector<qwen3::ChatMessage> msgs = {{"user", "Reply with the Chinese phrase: 你好世界"}};
    std::string emitted;
    bool saw_replacement_in_chunk = false;
    auto cb = [&](std::string_view chunk, int32_t) {
        if (chunk.find("\xef\xbf\xbd") != std::string_view::npos) {
            saw_replacement_in_chunk = true;
        }
        emitted += chunk;
    };
    auto r = (*e)->generate(msgs, cfg, cb, nullptr);
    REQUIRE(r);
    REQUIRE(!saw_replacement_in_chunk);
    REQUIRE(emitted.find("\xef\xbf\xbd") == std::string::npos);
}

TEST_CASE("Engine honors stop sequences", "[engine][stop]") {
    const char* st = std::getenv("QWEN3_4B_ST");
    if (!st) { SUCCEED("skipped"); return; }

    qwen3::RunConfig cfg;
    cfg.model_path_target = st;
    cfg.ctx_size_target = 4096;
    cfg.max_tokens = 200;
    cfg.enable_thinking = false;
    cfg.sampling.temperature = 0.0;
    cfg.stop_sequences = {"."};

    auto e = qwen3::Engine::create(cfg);
    REQUIRE(e);
    std::vector<qwen3::ChatMessage> msgs = {{"user", "Reply with 'The cat sat.'"}};
    auto r = (*e)->generate(msgs, cfg, nullptr, nullptr);
    REQUIRE(r);
    REQUIRE(r->finish_reason == "stop");
    REQUIRE(r->text.find('.') == std::string::npos);
}

TEST_CASE("Engine::generate honors cancel atomic", "[engine][cancel]") {
    const char* st = std::getenv("QWEN3_4B_ST");
    if (!st) { SUCCEED("skipped"); return; }

    qwen3::RunConfig cfg;
    cfg.model_path_target = st;
    cfg.ctx_size_target = 4096;
    cfg.max_tokens = 500;
    cfg.enable_thinking = false;

    auto e = qwen3::Engine::create(cfg);
    REQUIRE(e);

    std::atomic<bool> cancel{false};
    std::vector<qwen3::ChatMessage> msgs = {
        {"user", "Count slowly from 1 to 1000."}};

    std::thread canceller([&]{
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
        cancel.store(true);
    });

    auto r = (*e)->generate(msgs, cfg, nullptr, &cancel);
    canceller.join();
    REQUIRE(r);
    REQUIRE(r->finish_reason == "cancelled");
    REQUIRE(r->tokens_generated < 500);
}
