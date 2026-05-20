#include <catch2/catch_test_macros.hpp>
#include "core/config.h"

TEST_CASE("RunConfig parses default JSON") {
    std::string j = R"({
        "model_path_target": "qwen3-4b.safetensors"
    })";
    auto r = qwen3::RunConfig::from_json(j);
    REQUIRE(r);
    REQUIRE(r->model_path_target == "qwen3-4b.safetensors");
    REQUIRE(r->sampling.temperature == 0.7);
    REQUIRE(r->ctx_size_target == 16384);
    REQUIRE(r->enable_thinking == true);
}

TEST_CASE("RunConfig round-trips through JSON") {
    qwen3::RunConfig c;
    c.model_path_target = "a.safetensors";
    c.enable_thinking   = false;
    c.max_tokens        = 512;
    auto round = qwen3::RunConfig::from_json(c.to_json());
    REQUIRE(round);
    REQUIRE(round->model_path_target == "a.safetensors");
    REQUIRE(round->enable_thinking == false);
    REQUIRE(round->max_tokens == 512);
}

TEST_CASE("RunConfig rejects malformed JSON") {
    auto r = qwen3::RunConfig::from_json("{not json");
    REQUIRE(!r);
}

TEST_CASE("RunConfig round-trips stop_sequences") {
    qwen3::RunConfig c;
    c.model_path_target = "x.safetensors";
    c.stop_sequences = {"\n\nUser:", "<END>"};
    auto round = qwen3::RunConfig::from_json(c.to_json());
    REQUIRE(round);
    REQUIRE(round->stop_sequences.size() == 2);
    REQUIRE(round->stop_sequences[0] == "\n\nUser:");
    REQUIRE(round->stop_sequences[1] == "<END>");
}
