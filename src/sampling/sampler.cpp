#include "sampling/sampler.h"

#include <mlx/ops.h>
#include <mlx/random.h>
#include <mlx/transforms.h>

#include <cmath>
#include <limits>

namespace qwen3 {

Sampler::Sampler(const SamplingConfig& config)
    : config_(config),
      rng_(static_cast<std::mt19937::result_type>(config.seed)),
      mlx_key_(mlx::core::random::key(static_cast<uint64_t>(config.seed))) {}

void Sampler::reset() {
    rng_.seed(static_cast<std::mt19937::result_type>(config_.seed));
    mlx_key_ = mlx::core::random::key(static_cast<uint64_t>(config_.seed));
}

mlx::core::array Sampler::sample_on_device(const mlx::core::array& logits) {
    using namespace mlx::core;

    array logits_f32 = (logits.dtype() == float32)
        ? logits
        : astype(logits, float32);

    if (config_.temperature <= 0.0 || config_.top_k == 1) {
        return astype(argmax(logits_f32, -1, false), int32);
    }

    float scale = 1.0f / std::max(1e-6f, static_cast<float>(config_.temperature));
    array scaled = multiply(logits_f32, array(scale));

    int vocab = static_cast<int>(logits_f32.shape().back());
    if (config_.top_k > 0 && config_.top_k < vocab) {
        array topk_vals = topk(scaled, config_.top_k, -1);
        array threshold = slice(
            topk_vals,
            Shape{config_.top_k - 1},
            Shape{config_.top_k});
        array neg_inf = array(-std::numeric_limits<float>::infinity());
        scaled = where(less(scaled, threshold), neg_inf, scaled);
    }

    auto [new_key, sub_key] = random::split(mlx_key_);
    mlx_key_ = new_key;
    array sampled = random::categorical(scaled, -1, std::optional<array>(sub_key));
    return astype(sampled, int32);
}

} // namespace qwen3
