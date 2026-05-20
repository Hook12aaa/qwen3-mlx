#pragma once

#include "core/config.h"

#include <mlx/array.h>

#include <cstdint>
#include <random>

namespace qwen3 {

class Sampler {
public:
    explicit Sampler(const SamplingConfig& config);

    mlx::core::array sample_on_device(const mlx::core::array& logits);

    void reset();

private:
    SamplingConfig config_;
    std::mt19937 rng_;
    mlx::core::array mlx_key_;
};

} // namespace qwen3
