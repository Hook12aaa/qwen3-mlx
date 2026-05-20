#include "model/qwen3.h"

#include <mlx/array.h>
#include <mlx/compile.h>
#include <mlx/dtype.h>
#include <mlx/fast.h>
#include <mlx/ops.h>

#include <cmath>
#include <functional>
#include <optional>
#include <utility>
#include <vector>

namespace qwen3 {

using mlx::core::array;

namespace {

constexpr int kQuantGroupSize = 64;
constexpr int kQuantBits = 4;
constexpr float kRmsNormEps = 1e-6f;

array qmatmul(const array& x,
              const array& w,
              const array& scales,
              const array& biases) {
    return mlx::core::quantized_matmul(
        x, w, scales,
        std::optional<array>(biases),
        true,
        std::optional<int>(kQuantGroupSize),
        std::optional<int>(kQuantBits));
}

const auto& compiled_swiglu_activation() {
    static auto fn = mlx::core::compile(
        +[](const std::vector<array>& inputs) -> std::vector<array> {
            const array& gate = inputs[0];
            const array& up   = inputs[1];
            array activated = mlx::core::multiply(
                mlx::core::multiply(gate, mlx::core::sigmoid(gate)), up);
            return {activated};
        },
        true);
    return fn;
}

array swiglu_activation(const array& gate, const array& up) {
    auto out = compiled_swiglu_activation()(std::vector<array>{gate, up});
    return out[0];
}

const auto& compiled_residual_add() {
    static auto fn = mlx::core::compile(
        +[](const std::vector<array>& inputs) -> std::vector<array> {
            return {mlx::core::add(inputs[0], inputs[1])};
        },
        true);
    return fn;
}

array residual_add(const array& a, const array& b) {
    auto out = compiled_residual_add()(std::vector<array>{a, b});
    return out[0];
}

array lm_head_project(const array& normed, const Qwen3Weights& w) {
    if (w.tie_word_embeddings) {
        return mlx::core::quantized_matmul(
            normed,
            *w.embedding,
            *w.embedding_scales,
            std::optional<array>(*w.embedding_biases),
            true,
            std::optional<int>(kQuantGroupSize),
            std::optional<int>(kQuantBits));
    }

    if (w.lm_head_scales.has_value() && w.lm_head_biases.has_value()) {
        return mlx::core::quantized_matmul(
            normed, w.lm_head_w, *w.lm_head_scales,
            std::optional<array>(*w.lm_head_biases),
            true,
            std::optional<int>(kQuantGroupSize),
            std::optional<int>(kQuantBits));
    }

    return mlx::core::matmul(normed, w.lm_head_w);
}

} // namespace

array embedding_lookup(
    const array& embedding_table,
    const std::vector<int32_t>& token_ids
) {
    array ids(token_ids.begin(),
              mlx::core::Shape{static_cast<int32_t>(token_ids.size())},
              mlx::core::int32);
    array out = mlx::core::take(embedding_table, ids, 0);
    return mlx::core::expand_dims(out, 0);
}

array embedding_lookup_array(
    const array& embedding_table,
    const array& token_ids
) {
    array ids = (token_ids.dtype() == mlx::core::int32)
        ? token_ids
        : mlx::core::astype(token_ids, mlx::core::int32);
    array flat = mlx::core::reshape(ids, mlx::core::Shape{static_cast<int>(ids.size())});
    array out = mlx::core::take(embedding_table, flat, 0);
    return mlx::core::expand_dims(out, 0);
}

array rms_norm(const array& x, const array& weight, float eps) {
    return mlx::core::fast::rms_norm(x, std::optional<array>(weight), eps);
}

array attention(
    const array& x,
    const LayerWeights& w,
    KVCache& cache,
    int layer_idx,
    int position,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    double rope_theta
) {
    int batch = x.shape(0);
    int seq_len = x.shape(1);

    array q = qmatmul(x, w.attn_q_w, w.attn_q_scales, w.attn_q_biases);
    array k = qmatmul(x, w.attn_k_w, w.attn_k_scales, w.attn_k_biases);
    array v = qmatmul(x, w.attn_v_w, w.attn_v_scales, w.attn_v_biases);

    mlx::core::Shape q_shape{batch, seq_len, n_heads, head_dim};
    mlx::core::Shape kv_shape{batch, seq_len, n_kv_heads, head_dim};
    array q_r = mlx::core::reshape(q, q_shape);
    array k_r = mlx::core::reshape(k, kv_shape);
    array v_r = mlx::core::reshape(v, kv_shape);

    array q_normed = rms_norm(q_r, w.attn_q_norm_w, kRmsNormEps);
    array k_normed = rms_norm(k_r, w.attn_k_norm_w, kRmsNormEps);

    array q_t = mlx::core::transpose(q_normed, {0, 2, 1, 3});
    array k_t = mlx::core::transpose(k_normed, {0, 2, 1, 3});
    array v_t = mlx::core::transpose(v_r, {0, 2, 1, 3});

    float scale_f = 1.0f / std::sqrt(static_cast<float>(head_dim));
    float rope_scale = 1.0f;

    array q_rope = mlx::core::fast::rope(
        q_t, head_dim, false,
        std::optional<float>(static_cast<float>(rope_theta)),
        rope_scale, position);
    array k_rope = mlx::core::fast::rope(
        k_t, head_dim, false,
        std::optional<float>(static_cast<float>(rope_theta)),
        rope_scale, position);

    int end = position + seq_len;
    array k_full = mlx::core::slice_update(
        cache.k(layer_idx), k_rope,
        mlx::core::Shape{0, 0, position, 0},
        mlx::core::Shape{1, n_kv_heads, end, head_dim});
    array v_full = mlx::core::slice_update(
        cache.v(layer_idx), v_t,
        mlx::core::Shape{0, 0, position, 0},
        mlx::core::Shape{1, n_kv_heads, end, head_dim});
    cache.set_k(layer_idx, k_full);
    cache.set_v(layer_idx, v_full);

    array k_used = mlx::core::slice(
        k_full,
        mlx::core::Shape{0, 0, 0, 0},
        mlx::core::Shape{1, n_kv_heads, end, head_dim});
    array v_used = mlx::core::slice(
        v_full,
        mlx::core::Shape{0, 0, 0, 0},
        mlx::core::Shape{1, n_kv_heads, end, head_dim});

    std::string mask_mode = (seq_len > 1) ? std::string("causal") : std::string("");
    array attn = mlx::core::fast::scaled_dot_product_attention(
        q_rope, k_used, v_used, scale_f, mask_mode);

    array attn_t = mlx::core::transpose(attn, {0, 2, 1, 3});
    array attn_flat = mlx::core::reshape(
        attn_t, mlx::core::Shape{batch, seq_len, n_heads * head_dim});

    return qmatmul(attn_flat, w.attn_o_w, w.attn_o_scales, w.attn_o_biases);
}

array swiglu_ffn(const array& x, const LayerWeights& w) {
    array gate = qmatmul(x, w.ffn_gate_w, w.ffn_gate_scales, w.ffn_gate_biases);
    array up   = qmatmul(x, w.ffn_up_w,   w.ffn_up_scales,   w.ffn_up_biases);
    array activated = swiglu_activation(gate, up);
    return qmatmul(activated, w.ffn_down_w, w.ffn_down_scales, w.ffn_down_biases);
}

array qwen3_layer(
    const array& hidden,
    const LayerWeights& w,
    KVCache& cache,
    int layer_idx,
    int position,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    double rope_theta
) {
    array normed = rms_norm(hidden, w.attn_norm_w, kRmsNormEps);
    array attn_out = attention(normed, w, cache, layer_idx, position,
                               n_heads, n_kv_heads, head_dim, rope_theta);
    array h1 = residual_add(hidden, attn_out);

    array normed2 = rms_norm(h1, w.ffn_norm_w, kRmsNormEps);
    array ffn_out = swiglu_ffn(normed2, w);
    return residual_add(h1, ffn_out);
}

array qwen3_forward(
    const std::vector<int32_t>& token_ids,
    const Qwen3Weights& weights,
    KVCache& cache,
    int position
) {
    array hidden = embedding_lookup(*weights.embedding_dequantized, token_ids);

    for (int i = 0; i < weights.n_layers; ++i) {
        hidden = qwen3_layer(
            hidden, weights.layers[i], cache, i, position,
            weights.n_heads, weights.n_kv_heads, weights.head_dim,
            weights.rope_theta);
    }

    array normed = rms_norm(hidden, weights.final_norm_w, kRmsNormEps);
    return lm_head_project(normed, weights);
}

array qwen3_forward_token(
    const array& token_id,
    const Qwen3Weights& weights,
    KVCache& cache,
    int position
) {
    array hidden = embedding_lookup_array(*weights.embedding_dequantized, token_id);

    for (int i = 0; i < weights.n_layers; ++i) {
        hidden = qwen3_layer(
            hidden, weights.layers[i], cache, i, position,
            weights.n_heads, weights.n_kv_heads, weights.head_dim,
            weights.rope_theta);
    }

    array normed = rms_norm(hidden, weights.final_norm_w, kRmsNormEps);
    return lm_head_project(normed, weights);
}

} // namespace qwen3
