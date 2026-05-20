#include <catch2/catch_test_macros.hpp>

#include <chrono>
#include <cstdlib>
#include <filesystem>

#include "model/weights.h"

TEST_CASE("Weights loader requires safetensors_dir", "[weights]") {
    qwen3::WeightLoadOptions opts;
    auto r = qwen3::load_qwen3_weights(opts);
    REQUIRE(!r);
    REQUIRE(r.error().message == "safetensors_dir required");
}

TEST_CASE("Weights loader requires cache_dir", "[weights]") {
    qwen3::WeightLoadOptions opts;
    opts.safetensors_dir = "/nonexistent";
    auto r = qwen3::load_qwen3_weights(opts);
    REQUIRE(!r);
    REQUIRE(r.error().message == "cache_dir required");
}

TEST_CASE("Weights load + quantize (integration)", "[weights][integration]") {
    const char* path = std::getenv("QWEN3_4B_ST");
    if (!path) {
        SUCCEED("skipped: set QWEN3_4B_ST to qwen3-4b safetensors dir");
        return;
    }

    qwen3::WeightLoadOptions opts;
    opts.safetensors_dir = path;
    opts.cache_dir = "/tmp/qwen3-weights-test-cache";
    opts.quant_group_size = 64;
    opts.quant_bits = 4;
    std::filesystem::remove_all(opts.cache_dir);

    auto r = qwen3::load_qwen3_weights(opts);
    if (!r) {
        FAIL(r.error().message);
    }
    REQUIRE(r->n_layers == 36);
    REQUIRE(r->hidden_size == 2560);
    REQUIRE(r->vocab_size == 151936);
    REQUIRE(r->n_heads == 32);
    REQUIRE(r->n_kv_heads == 8);
    REQUIRE(r->head_dim == 128);
    REQUIRE(r->intermediate_size == 9728);
    REQUIRE(r->tie_word_embeddings == true);
    REQUIRE(r->embedding.has_value());
    REQUIRE(static_cast<int>(r->layers.size()) == r->n_layers);
}

TEST_CASE("Weights second load uses cache", "[weights][integration]") {
    const char* path = std::getenv("QWEN3_4B_ST");
    if (!path) {
        SUCCEED("skipped");
        return;
    }

    qwen3::WeightLoadOptions opts;
    opts.safetensors_dir = path;
    opts.cache_dir = "/tmp/qwen3-weights-test-cache";

    auto t0 = std::chrono::steady_clock::now();
    auto r = qwen3::load_qwen3_weights(opts);
    auto t1 = std::chrono::steady_clock::now();
    if (!r) {
        FAIL(r.error().message);
    }
    double seconds = std::chrono::duration<double>(t1 - t0).count();
    REQUIRE(seconds < 30.0);
    REQUIRE(r->n_layers == 36);
}
