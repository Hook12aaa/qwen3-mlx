#include <catch2/catch_test_macros.hpp>

#include <mlx/array.h>
#include <mlx/dtype.h>
#include <mlx/transforms.h>

#include <vector>

#include "core/config.h"
#include "sampling/sampler.h"

static mlx::core::array make_logits(const std::vector<float>& values) {
    return mlx::core::array(
        values.data(),
        mlx::core::Shape{static_cast<int>(values.size())},
        mlx::core::float32);
}

TEST_CASE("Sampler greedy picks argmax at temp=0", "[sampler]") {
    qwen3::SamplingConfig cfg;
    cfg.temperature = 0.0;
    cfg.top_k = 1;
    cfg.seed = 42;
    qwen3::Sampler s(cfg);
    auto logits = make_logits({0.1f, 5.0f, 0.2f, 1.0f});
    mlx::core::array tok_arr = s.sample_on_device(logits);
    mlx::core::eval(tok_arr);
    int32_t token = tok_arr.item<int32_t>();
    REQUIRE(token == 1);
}

TEST_CASE("Sampler with top_k=1 is deterministic", "[sampler]") {
    qwen3::SamplingConfig cfg;
    cfg.temperature = 0.7;
    cfg.top_k = 1;
    cfg.seed = 42;
    qwen3::Sampler s(cfg);
    auto logits = make_logits({0.1f, 5.0f, 0.2f, 1.0f});
    mlx::core::array t1_arr = s.sample_on_device(logits);
    mlx::core::eval(t1_arr);
    int32_t t1 = t1_arr.item<int32_t>();
    mlx::core::array t2_arr = s.sample_on_device(logits);
    mlx::core::eval(t2_arr);
    int32_t t2 = t2_arr.item<int32_t>();
    REQUIRE(t1 == 1);
    REQUIRE(t2 == 1);
}
