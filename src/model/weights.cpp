#include "model/weights.h"

#include <fmt/format.h>
#include <mlx/io.h>
#include <mlx/ops.h>
#include <mlx/transforms.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace qwen3 {

namespace fs = std::filesystem;
using json = nlohmann::json;
using mlx::core::array;

namespace {

Result<json> read_config(const fs::path& dir) {
    std::ifstream f(dir / "config.json");
    if (!f) {
        return std::unexpected(Error{fmt::format("cannot open {}", (dir / "config.json").string())});
    }
    json j;
    try {
        f >> j;
    } catch (const std::exception& e) {
        return std::unexpected(Error{fmt::format("config.json parse error: {}", e.what())});
    }
    return j;
}

std::vector<fs::path> safetensors_files(const fs::path& dir) {
    std::vector<fs::path> out;
    if (!fs::exists(dir) || !fs::is_directory(dir)) return out;
    for (const auto& e : fs::directory_iterator(dir)) {
        if (e.path().extension() == ".safetensors") out.push_back(e.path());
    }
    std::sort(out.begin(), out.end());
    return out;
}

fs::path cache_path_for(const WeightLoadOptions& opts) {
    return fs::path(opts.cache_dir) /
           fmt::format("qwen3-4b-q{}_g{}.safetensors", opts.quant_bits, opts.quant_group_size);
}

bool starts_with(std::string_view s, std::string_view p) {
    return s.size() >= p.size() && s.compare(0, p.size(), p) == 0;
}

bool ends_with(std::string_view s, std::string_view p) {
    return s.size() >= p.size() && s.compare(s.size() - p.size(), p.size(), p) == 0;
}

Result<std::string> hf_to_internal(const std::string& hf) {
    if (hf == "model.embed_tokens.weight") return std::string{"tok_embeddings.weight"};
    if (hf == "model.norm.weight")         return std::string{"norm.weight"};
    if (hf == "lm_head.weight")            return std::string{"output.weight"};
    if (!starts_with(hf, "model.layers.")) {
        return std::unexpected(Error{fmt::format("unrecognized tensor key: {}", hf)});
    }
    std::string rest = hf.substr(std::string_view{"model.layers."}.size());
    auto dot = rest.find('.');
    if (dot == std::string::npos) {
        return std::unexpected(Error{fmt::format("malformed layer key: {}", hf)});
    }
    int layer = std::stoi(rest.substr(0, dot));
    std::string tail = rest.substr(dot + 1);
    std::string suffix;
    if      (tail == "self_attn.q_proj.weight")          suffix = "attention.wq.weight";
    else if (tail == "self_attn.k_proj.weight")          suffix = "attention.wk.weight";
    else if (tail == "self_attn.v_proj.weight")          suffix = "attention.wv.weight";
    else if (tail == "self_attn.o_proj.weight")          suffix = "attention.wo.weight";
    else if (tail == "self_attn.q_norm.weight")          suffix = "attention.q_norm.weight";
    else if (tail == "self_attn.k_norm.weight")          suffix = "attention.k_norm.weight";
    else if (tail == "mlp.gate_proj.weight")             suffix = "feed_forward.w1.weight";
    else if (tail == "mlp.up_proj.weight")               suffix = "feed_forward.w3.weight";
    else if (tail == "mlp.down_proj.weight")             suffix = "feed_forward.w2.weight";
    else if (tail == "input_layernorm.weight")           suffix = "attention_norm.weight";
    else if (tail == "post_attention_layernorm.weight")  suffix = "ffn_norm.weight";
    else {
        return std::unexpected(Error{fmt::format("unrecognized layer tail: {}", tail)});
    }
    return fmt::format("layers.{}.{}", layer, suffix);
}

bool is_quantizable_weight(const std::string& name) {
    if (!ends_with(name, ".weight")) return false;
    if (name == "norm.weight") return false;
    if (ends_with(name, "_norm.weight")) return false;
    if (ends_with(name, "attention_norm.weight")) return false;
    if (ends_with(name, "ffn_norm.weight")) return false;
    if (name == "output.weight") return true;
    if (name == "tok_embeddings.weight") return true;
    return name.find(".attention.w") != std::string::npos ||
           name.find(".feed_forward.w") != std::string::npos;
}

void assign_to_layer(LayerWeights& L, std::string_view suffix, array a) {
    if      (suffix == "attention.wq.weight")       L.attn_q_w = std::move(a);
    else if (suffix == "attention.wq.scales")       L.attn_q_scales = std::move(a);
    else if (suffix == "attention.wq.biases")       L.attn_q_biases = std::move(a);
    else if (suffix == "attention.wk.weight")       L.attn_k_w = std::move(a);
    else if (suffix == "attention.wk.scales")       L.attn_k_scales = std::move(a);
    else if (suffix == "attention.wk.biases")       L.attn_k_biases = std::move(a);
    else if (suffix == "attention.wv.weight")       L.attn_v_w = std::move(a);
    else if (suffix == "attention.wv.scales")       L.attn_v_scales = std::move(a);
    else if (suffix == "attention.wv.biases")       L.attn_v_biases = std::move(a);
    else if (suffix == "attention.wo.weight")       L.attn_o_w = std::move(a);
    else if (suffix == "attention.wo.scales")       L.attn_o_scales = std::move(a);
    else if (suffix == "attention.wo.biases")       L.attn_o_biases = std::move(a);
    else if (suffix == "feed_forward.w1.weight")    L.ffn_gate_w = std::move(a);
    else if (suffix == "feed_forward.w1.scales")    L.ffn_gate_scales = std::move(a);
    else if (suffix == "feed_forward.w1.biases")    L.ffn_gate_biases = std::move(a);
    else if (suffix == "feed_forward.w3.weight")    L.ffn_up_w = std::move(a);
    else if (suffix == "feed_forward.w3.scales")    L.ffn_up_scales = std::move(a);
    else if (suffix == "feed_forward.w3.biases")    L.ffn_up_biases = std::move(a);
    else if (suffix == "feed_forward.w2.weight")    L.ffn_down_w = std::move(a);
    else if (suffix == "feed_forward.w2.scales")    L.ffn_down_scales = std::move(a);
    else if (suffix == "feed_forward.w2.biases")    L.ffn_down_biases = std::move(a);
    else if (suffix == "attention_norm.weight")     L.attn_norm_w = std::move(a);
    else if (suffix == "ffn_norm.weight")           L.ffn_norm_w = std::move(a);
    else if (suffix == "attention.q_norm.weight")   L.attn_q_norm_w = std::move(a);
    else if (suffix == "attention.k_norm.weight")   L.attn_k_norm_w = std::move(a);
}

Result<void> distribute_tensor(Qwen3Weights& w,
                               const std::string& name,
                               array a) {
    if (name == "tok_embeddings.weight") {
        w.embedding = std::move(a);
        return {};
    }
    if (name == "tok_embeddings.scales") {
        w.embedding_scales = std::move(a);
        return {};
    }
    if (name == "tok_embeddings.biases") {
        w.embedding_biases = std::move(a);
        return {};
    }
    if (name == "norm.weight") {
        w.final_norm_w = std::move(a);
        return {};
    }
    if (name == "output.weight") {
        w.lm_head_w = std::move(a);
        return {};
    }
    if (name == "output.scales") {
        w.lm_head_scales = std::move(a);
        return {};
    }
    if (name == "output.biases") {
        w.lm_head_biases = std::move(a);
        return {};
    }
    if (!starts_with(name, "layers.")) {
        return std::unexpected(Error{fmt::format("unknown internal key: {}", name)});
    }
    std::string rest = name.substr(std::string_view{"layers."}.size());
    auto dot = rest.find('.');
    if (dot == std::string::npos) {
        return std::unexpected(Error{fmt::format("malformed internal key: {}", name)});
    }
    int idx = std::stoi(rest.substr(0, dot));
    if (idx < 0 || idx >= w.n_layers) {
        return std::unexpected(Error{fmt::format("layer index {} out of range (n_layers={})", idx, w.n_layers)});
    }
    std::string suffix = rest.substr(dot + 1);
    assign_to_layer(w.layers[idx], suffix, std::move(a));
    return {};
}

Result<Qwen3Weights> load_from_cache(const fs::path& cache,
                                     Qwen3Weights w) {
    auto [tensors, metadata] = mlx::core::load_safetensors(cache.string());
    w.layers.assign(w.n_layers, LayerWeights{});
    for (auto& [name, arr] : tensors) {
        auto r = distribute_tensor(w, name, std::move(arr));
        if (!r) return std::unexpected(r.error());
    }
    if (w.tie_word_embeddings) {
        if (!w.embedding.has_value()) {
            return std::unexpected(Error{"tied embeddings: tok_embeddings.weight missing in cache"});
        }
    }
    return w;
}

Result<Qwen3Weights> build_and_cache(const WeightLoadOptions& opts,
                                     const fs::path& cache,
                                     Qwen3Weights w) {
    auto files = safetensors_files(opts.safetensors_dir);
    if (files.empty()) {
        return std::unexpected(Error{fmt::format("no .safetensors in {}", opts.safetensors_dir)});
    }

    std::unordered_map<std::string, array> raw;
    for (const auto& f : files) {
        auto [tensors, metadata] = mlx::core::load_safetensors(f.string());
        for (auto& [k, a] : tensors) {
            raw.emplace(k, std::move(a));
        }
    }

    std::unordered_map<std::string, array> renamed;
    renamed.reserve(raw.size());
    for (auto& [hf, a] : raw) {
        auto internal_r = hf_to_internal(hf);
        if (!internal_r) {
            return std::unexpected(internal_r.error());
        }
        renamed.emplace(*internal_r, std::move(a));
    }
    raw.clear();

    std::unordered_map<std::string, array> out;
    out.reserve(renamed.size() * 2);
    for (auto& [name, a] : renamed) {
        array prepared = (a.dtype() == mlx::core::float16)
                             ? a
                             : mlx::core::astype(a, mlx::core::float16);
        if (!is_quantizable_weight(name)) {
            out.emplace(name, std::move(prepared));
            continue;
        }
        auto qparts = mlx::core::quantize(prepared, opts.quant_group_size, opts.quant_bits);
        if (qparts.size() != 3) {
            return std::unexpected(Error{fmt::format(
                "quantize returned {} arrays, expected 3 for {}", qparts.size(), name)});
        }
        std::string base = name.substr(0, name.size() - std::string_view{".weight"}.size());
        out.emplace(base + ".weight", std::move(qparts[0]));
        out.emplace(base + ".scales", std::move(qparts[1]));
        out.emplace(base + ".biases", std::move(qparts[2]));
        mlx::core::eval(out.at(base + ".weight"),
                        out.at(base + ".scales"),
                        out.at(base + ".biases"));
    }
    renamed.clear();

    for (auto& [k, a] : out) {
        mlx::core::eval(a);
    }

    mlx::core::save_safetensors(cache.string(), out);

    w.layers.assign(w.n_layers, LayerWeights{});
    for (auto& [name, arr] : out) {
        auto r = distribute_tensor(w, name, std::move(arr));
        if (!r) return std::unexpected(r.error());
    }
    if (w.tie_word_embeddings && !w.embedding.has_value()) {
        return std::unexpected(Error{"tied embeddings: tok_embeddings.weight missing after quantize"});
    }
    return w;
}

} // namespace

Result<Qwen3Weights> load_qwen3_weights(const WeightLoadOptions& opts) {
    if (opts.safetensors_dir.empty()) {
        return std::unexpected(Error{"safetensors_dir required"});
    }
    if (opts.cache_dir.empty()) {
        return std::unexpected(Error{"cache_dir required"});
    }
    if (opts.quant_group_size <= 0 || opts.quant_bits <= 0) {
        return std::unexpected(Error{"quant_group_size and quant_bits must be positive"});
    }

    auto config_r = read_config(opts.safetensors_dir);
    if (!config_r) return std::unexpected(config_r.error());
    const auto& cfg = *config_r;

    Qwen3Weights w;
    w.n_layers           = cfg.value("num_hidden_layers", 36);
    w.hidden_size        = cfg.value("hidden_size", 2560);
    w.n_heads            = cfg.value("num_attention_heads", 32);
    w.n_kv_heads         = cfg.value("num_key_value_heads", 8);
    w.head_dim           = cfg.value("head_dim", 128);
    w.intermediate_size  = cfg.value("intermediate_size", 9728);
    w.vocab_size         = cfg.value("vocab_size", 151936);
    w.rope_theta         = cfg.value("rope_theta", 1000000.0);
    w.tie_word_embeddings = cfg.value("tie_word_embeddings", false);

    std::error_code ec;
    fs::create_directories(opts.cache_dir, ec);
    if (ec) {
        return std::unexpected(Error{fmt::format("cannot create cache_dir {}: {}", opts.cache_dir, ec.message())});
    }

    auto cache = cache_path_for(opts);
    try {
        Result<Qwen3Weights> loaded = fs::exists(cache)
            ? load_from_cache(cache, std::move(w))
            : build_and_cache(opts, cache, std::move(w));
        if (!loaded) return loaded;

        Qwen3Weights& wl = *loaded;
        if (!wl.embedding.has_value() ||
            !wl.embedding_scales.has_value() ||
            !wl.embedding_biases.has_value()) {
            return std::unexpected(Error{
                "embedding quantized parts (weight/scales/biases) missing; delete the cache file to regenerate"});
        }
        array deq = mlx::core::dequantize(
            *wl.embedding,
            *wl.embedding_scales,
            std::optional<array>(*wl.embedding_biases),
            std::optional<int>(opts.quant_group_size),
            std::optional<int>(opts.quant_bits));
        mlx::core::eval(deq);
        wl.embedding_dequantized = std::move(deq);
        return loaded;
    } catch (const std::exception& e) {
        return std::unexpected(Error{fmt::format("weights load failed: {}", e.what())});
    }
}

} // namespace qwen3
