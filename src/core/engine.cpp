#include "core/engine.h"

#include "model/kv_cache.h"
#include "model/qwen3.h"
#include "model/streaming_detokenizer.h"
#include "model/weights.h"
#include "sampling/sampler.h"
#include "tokenizer/chat_template.h"
#include "tokenizer/tokenizer.h"

#include <mlx/array.h>
#include <mlx/device.h>
#include <mlx/memory.h>
#include <mlx/ops.h>
#include <mlx/transforms.h>
#include <mlx/backend/metal/metal.h>

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <utility>
#include <variant>
#include <vector>

namespace qwen3 {
namespace fs = std::filesystem;

namespace {

void apply_metal_residency_hint() {
    if (!mlx::core::metal::is_available()) return;
    const auto& info = mlx::core::device_info(
        mlx::core::Device(mlx::core::Device::gpu));
    auto it = info.find("max_recommended_working_set_size");
    if (it == info.end()) return;
    if (!std::holds_alternative<size_t>(it->second)) return;
    size_t max_rec = std::get<size_t>(it->second);
    if (max_rec == 0) return;
    mlx::core::set_wired_limit(max_rec);
}

} // namespace

struct Engine::Impl {
    Qwen3Weights weights;
    std::unique_ptr<Tokenizer> tokenizer;
    std::unique_ptr<StreamingDetokenizer> detok;
};

Engine::~Engine() = default;
Engine::Engine(Engine&&) noexcept = default;
Engine& Engine::operator=(Engine&&) noexcept = default;

Result<std::unique_ptr<Engine>> Engine::create(const RunConfig& config) {
    if (config.model_path_target.empty()) {
        return std::unexpected(Error{"model_path_target required"});
    }

    fs::path target_path(config.model_path_target);
    if (!fs::exists(target_path)) {
        return std::unexpected(Error{
            "model_path_target does not exist: " + config.model_path_target});
    }
    if (!fs::is_directory(target_path)) {
        return std::unexpected(Error{
            "model_path_target must be a directory containing safetensors and tokenizer.json: "
            + config.model_path_target});
    }

    apply_metal_residency_hint();

    auto engine = std::unique_ptr<Engine>(new Engine());
    engine->impl_ = std::make_unique<Impl>();

    WeightLoadOptions wopts;
    wopts.safetensors_dir = config.model_path_target;
    const char* home_env = std::getenv("HOME");
    std::string home = home_env ? std::string(home_env) : std::string("/tmp");
    wopts.cache_dir = (fs::path(home) / ".cache" / "qwen3-metal").string();
    auto w = load_qwen3_weights(wopts);
    if (!w) return std::unexpected(w.error());
    engine->impl_->weights = std::move(*w);

    fs::path tok_path = target_path / "tokenizer.json";
    auto t = Tokenizer::from_file(tok_path.string());
    if (!t) return std::unexpected(t.error());
    engine->impl_->tokenizer = std::make_unique<Tokenizer>(std::move(*t));
    engine->impl_->detok = std::make_unique<StreamingDetokenizer>(*engine->impl_->tokenizer);

    return engine;
}

Result<GenerateResult> Engine::generate(
    const std::vector<ChatMessage>& messages,
    const RunConfig& config,
    TokenCallback on_token,
    std::atomic<bool>* cancel
) {
    auto& w = impl_->weights;
    auto& tok = *impl_->tokenizer;
    impl_->detok->reset();

    std::string prompt = render_chat(messages, true, config.enable_thinking);
    std::vector<int32_t> prompt_ids = tok.encode(prompt);
    if (prompt_ids.empty()) {
        return std::unexpected(Error{"prompt tokenized to empty"});
    }
    if (static_cast<int>(prompt_ids.size()) >= config.ctx_size_target) {
        return std::unexpected(Error{
            "prompt longer than ctx_size_target"});
    }

    KVCacheParams kp;
    kp.n_layers = w.n_layers;
    kp.n_kv_heads = w.n_kv_heads;
    kp.head_dim = w.head_dim;
    kp.max_seq_len = config.ctx_size_target;
    KVCache cache(kp);

    auto t_start = std::chrono::steady_clock::now();

    mlx::core::array prompt_logits = qwen3_forward(prompt_ids, w, cache, 0);
    int prompt_len = static_cast<int>(prompt_ids.size());
    cache.advance(prompt_len);

    int last_seq = prompt_len - 1;
    mlx::core::array last_row = mlx::core::slice(
        prompt_logits,
        mlx::core::Shape{0, last_seq, 0},
        mlx::core::Shape{1, last_seq + 1, w.vocab_size});
    mlx::core::array last_logits = mlx::core::astype(
        mlx::core::reshape(last_row, mlx::core::Shape{w.vocab_size}),
        mlx::core::float32);

    Sampler sampler(config.sampling);
    mlx::core::array next_tok_arr = sampler.sample_on_device(last_logits);
    mlx::core::async_eval(std::vector<mlx::core::array>{next_tok_arr});

    auto t_first = std::chrono::steady_clock::now();

    GenerateResult result;
    bool in_think = false;
    std::string pending;
    const int32_t THINK_OPEN = tok.think_open_id();
    const int32_t THINK_CLOSE = tok.think_close_id();
    const int32_t EOS = tok.eos_id();

    auto emit = [&](int32_t id) {
        std::string piece = impl_->detok->add_token(id);
        if (id == THINK_OPEN) {
            in_think = true;
            result.thinking += piece;
            ++result.thinking_tokens;
        } else if (id == THINK_CLOSE) {
            result.thinking += piece;
            ++result.thinking_tokens;
            in_think = false;
        } else if (in_think) {
            result.thinking += piece;
            ++result.thinking_tokens;
        } else {
            result.text += piece;
            pending += piece;
            ++result.tokens_generated;
            if (on_token) on_token(piece, id);
        }
    };

    bool stopped = false;
    int max_steps = config.max_tokens;
    for (int step = 1; step < max_steps; ++step) {
        if (cancel && cancel->load(std::memory_order_acquire)) {
            result.finish_reason = "cancelled";
            break;
        }
        if (cache.position() >= cache.max_seq_len()) {
            mlx::core::eval(next_tok_arr);
            int32_t tok_id = next_tok_arr.item<int32_t>();
            if (tok_id != EOS) emit(tok_id);
            next_tok_arr = mlx::core::array(EOS, mlx::core::int32);
            result.finish_reason = "length";
            break;
        }

        int pos = cache.position();
        mlx::core::array step_logits = qwen3_forward_token(next_tok_arr, w, cache, pos);
        cache.advance(1);

        mlx::core::array row = mlx::core::slice(
            step_logits,
            mlx::core::Shape{0, 0, 0},
            mlx::core::Shape{1, 1, w.vocab_size});
        mlx::core::array row_flat = mlx::core::astype(
            mlx::core::reshape(row, mlx::core::Shape{w.vocab_size}),
            mlx::core::float32);
        mlx::core::array new_next_tok = sampler.sample_on_device(row_flat);
        mlx::core::async_eval(std::vector<mlx::core::array>{new_next_tok});

        mlx::core::eval(next_tok_arr);
        int32_t emitted = next_tok_arr.item<int32_t>();
        if (emitted == EOS) {
            next_tok_arr = new_next_tok;
            result.finish_reason = "stop";
            break;
        }
        emit(emitted);
        if (!in_think) {
            for (const auto& s : config.stop_sequences) {
                if (s.empty()) continue;
                if (pending.size() >= s.size() &&
                    pending.compare(pending.size() - s.size(), s.size(), s) == 0) {
                    pending.resize(pending.size() - s.size());
                    result.text = pending;
                    result.finish_reason = "stop";
                    stopped = true;
                    break;
                }
            }
            if (stopped) {
                next_tok_arr = new_next_tok;
                break;
            }
        }
        next_tok_arr = new_next_tok;
    }

    if (result.finish_reason != "cancelled" && result.finish_reason != "stop") {
        mlx::core::eval(next_tok_arr);
        int32_t final_id = next_tok_arr.item<int32_t>();
        if (final_id != EOS) emit(final_id);
    }
    if (result.finish_reason.empty()) {
        result.finish_reason = "length";
    }

    auto t_end = std::chrono::steady_clock::now();
    result.speed.ttft_ms =
        std::chrono::duration<double, std::milli>(t_first - t_start).count();
    double gen_s = std::chrono::duration<double>(t_end - t_first).count();
    int total_gen = result.tokens_generated + result.thinking_tokens;
    result.speed.tokens_per_sec = gen_s > 0.0 ? (total_gen / gen_s) : 0.0;

    return result;
}

} // namespace qwen3
