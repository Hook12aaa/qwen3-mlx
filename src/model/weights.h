#pragma once

#include "core/types.h"

#include <mlx/array.h>

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace qwen3 {

struct WeightLoadOptions {
    std::string safetensors_dir;
    std::string cache_dir;
    int quant_group_size{64};
    int quant_bits{4};
};

struct LayerWeights {
    mlx::core::array attn_q_w{0.0f};
    mlx::core::array attn_q_scales{0.0f};
    mlx::core::array attn_q_biases{0.0f};
    mlx::core::array attn_k_w{0.0f};
    mlx::core::array attn_k_scales{0.0f};
    mlx::core::array attn_k_biases{0.0f};
    mlx::core::array attn_v_w{0.0f};
    mlx::core::array attn_v_scales{0.0f};
    mlx::core::array attn_v_biases{0.0f};
    mlx::core::array attn_o_w{0.0f};
    mlx::core::array attn_o_scales{0.0f};
    mlx::core::array attn_o_biases{0.0f};

    mlx::core::array ffn_gate_w{0.0f};
    mlx::core::array ffn_gate_scales{0.0f};
    mlx::core::array ffn_gate_biases{0.0f};
    mlx::core::array ffn_up_w{0.0f};
    mlx::core::array ffn_up_scales{0.0f};
    mlx::core::array ffn_up_biases{0.0f};
    mlx::core::array ffn_down_w{0.0f};
    mlx::core::array ffn_down_scales{0.0f};
    mlx::core::array ffn_down_biases{0.0f};

    mlx::core::array attn_norm_w{0.0f};
    mlx::core::array ffn_norm_w{0.0f};

    mlx::core::array attn_q_norm_w{0.0f};
    mlx::core::array attn_k_norm_w{0.0f};
};

struct Qwen3Weights {
    int n_layers{36};
    int hidden_size{2560};
    int n_heads{32};
    int n_kv_heads{8};
    int head_dim{128};
    int intermediate_size{9728};
    int vocab_size{151936};
    double rope_theta{1000000.0};
    bool tie_word_embeddings{true};

    std::optional<mlx::core::array> embedding;
    std::optional<mlx::core::array> embedding_scales;
    std::optional<mlx::core::array> embedding_biases;
    std::optional<mlx::core::array> embedding_dequantized;
    std::vector<LayerWeights> layers;
    mlx::core::array final_norm_w{0.0f};
    mlx::core::array lm_head_w{0.0f};
    std::optional<mlx::core::array> lm_head_scales;
    std::optional<mlx::core::array> lm_head_biases;
};

Result<Qwen3Weights> load_qwen3_weights(const WeightLoadOptions& opts);

} // namespace qwen3
