#pragma once

#include "model/weights.h"
#include "model/kv_cache.h"
#include "core/types.h"

#include <mlx/array.h>

#include <cstdint>
#include <vector>

namespace qwen3 {

mlx::core::array embedding_lookup(
    const mlx::core::array& embedding_table,
    const std::vector<int32_t>& token_ids);

mlx::core::array embedding_lookup_array(
    const mlx::core::array& embedding_table,
    const mlx::core::array& token_ids);

mlx::core::array rms_norm(
    const mlx::core::array& x,
    const mlx::core::array& weight,
    float eps = 1e-6f);

mlx::core::array attention(
    const mlx::core::array& x,
    const LayerWeights& w,
    KVCache& cache,
    int layer_idx,
    int position,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    double rope_theta);

mlx::core::array swiglu_ffn(
    const mlx::core::array& x,
    const LayerWeights& w);

mlx::core::array qwen3_layer(
    const mlx::core::array& hidden,
    const LayerWeights& w,
    KVCache& cache,
    int layer_idx,
    int position,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    double rope_theta);

mlx::core::array qwen3_forward(
    const std::vector<int32_t>& token_ids,
    const Qwen3Weights& weights,
    KVCache& cache,
    int position);

mlx::core::array qwen3_forward_token(
    const mlx::core::array& token_id,
    const Qwen3Weights& weights,
    KVCache& cache,
    int position);

} // namespace qwen3
