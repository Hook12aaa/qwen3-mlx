#include <catch2/catch_test_macros.hpp>

#include "model/kv_cache.h"

TEST_CASE("KVCache constructs with correct shape", "[kv_cache]") {
    qwen3::KVCacheParams p;
    p.n_layers = 36;
    p.n_kv_heads = 8;
    p.head_dim = 128;
    p.max_seq_len = 16384;
    qwen3::KVCache cache(p);
    REQUIRE(cache.position() == 0);
    REQUIRE(cache.n_layers() == 36);
    REQUIRE(cache.k(0).shape().size() == 4);
    REQUIRE(cache.k(0).shape(0) == 1);
    REQUIRE(cache.k(0).shape(1) == 8);
    REQUIRE(cache.k(0).shape(2) == 16384);
    REQUIRE(cache.k(0).shape(3) == 128);
    REQUIRE(cache.v(35).shape(3) == 128);
}

TEST_CASE("KVCache advances position when appending", "[kv_cache]") {
    qwen3::KVCacheParams p;
    p.n_layers = 36;
    p.n_kv_heads = 8;
    p.head_dim = 128;
    p.max_seq_len = 16384;
    qwen3::KVCache cache(p);
    cache.advance(12);
    REQUIRE(cache.position() == 12);
}

TEST_CASE("KVCache reset() returns to position 0", "[kv_cache]") {
    qwen3::KVCacheParams p;
    p.n_layers = 36;
    p.n_kv_heads = 8;
    p.head_dim = 128;
    p.max_seq_len = 16384;
    qwen3::KVCache cache(p);
    cache.advance(5);
    cache.reset();
    REQUIRE(cache.position() == 0);
}
