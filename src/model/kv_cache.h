#pragma once

#include <mlx/array.h>

#include <cstdint>
#include <vector>

namespace qwen3 {

struct KVCacheParams {
    int n_layers{36};
    int n_kv_heads{8};
    int head_dim{128};
    int max_seq_len{16384};
};

class KVCache {
public:
    explicit KVCache(const KVCacheParams& p);

    KVCache(const KVCache&) = delete;
    KVCache& operator=(const KVCache&) = delete;
    KVCache(KVCache&&) noexcept = default;
    KVCache& operator=(KVCache&&) noexcept = default;

    int position() const { return position_; }
    int n_layers() const { return params_.n_layers; }
    int n_kv_heads() const { return params_.n_kv_heads; }
    int head_dim() const { return params_.head_dim; }
    int max_seq_len() const { return params_.max_seq_len; }

    mlx::core::array& k(int layer) { return k_[layer]; }
    mlx::core::array& v(int layer) { return v_[layer]; }
    const mlx::core::array& k(int layer) const { return k_[layer]; }
    const mlx::core::array& v(int layer) const { return v_[layer]; }

    void set_k(int layer, mlx::core::array a) { k_[layer] = std::move(a); }
    void set_v(int layer, mlx::core::array a) { v_[layer] = std::move(a); }

    void advance(int n_new_tokens) { position_ += n_new_tokens; }
    void reset();

private:
    KVCacheParams params_;
    int position_{0};
    std::vector<mlx::core::array> k_;
    std::vector<mlx::core::array> v_;
};

} // namespace qwen3
