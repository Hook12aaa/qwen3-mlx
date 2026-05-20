#include "model/kv_cache.h"

#include <mlx/ops.h>
#include <mlx/dtype.h>

#include <utility>

namespace qwen3 {

KVCache::KVCache(const KVCacheParams& p) : params_(p) {
    mlx::core::Shape shape{1, p.n_kv_heads, p.max_seq_len, p.head_dim};
    k_.reserve(p.n_layers);
    v_.reserve(p.n_layers);
    for (int i = 0; i < p.n_layers; ++i) {
        k_.push_back(mlx::core::zeros(shape, mlx::core::float16));
        v_.push_back(mlx::core::zeros(shape, mlx::core::float16));
    }
}

void KVCache::reset() {
    position_ = 0;
    mlx::core::Shape shape{1, params_.n_kv_heads, params_.max_seq_len, params_.head_dim};
    for (int i = 0; i < params_.n_layers; ++i) {
        k_[i] = mlx::core::zeros(shape, mlx::core::float16);
        v_[i] = mlx::core::zeros(shape, mlx::core::float16);
    }
}

} // namespace qwen3
