#include <catch2/catch_test_macros.hpp>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include <mlx/array.h>
#include <mlx/dtype.h>
#include <mlx/ops.h>
#include <mlx/transforms.h>

#include "model/kv_cache.h"
#include "model/qwen3.h"
#include "model/weights.h"

namespace fs = std::filesystem;

TEST_CASE("Forward pass argmax matches mlx-lm reference", "[forward][integration]") {
    const char* st = std::getenv("QWEN3_4B_ST");
    if (!st) {
        SUCCEED("skipped: set QWEN3_4B_ST to qwen3-4b safetensors dir");
        return;
    }

    fs::path repo_root = fs::path(__FILE__).parent_path().parent_path();
    fs::path ref_path = repo_root / "tests" / "fixtures" / "forward_reference.json";
    std::ifstream rf(ref_path);
    REQUIRE(rf);
    nlohmann::json ref;
    rf >> ref;
    std::vector<int32_t> prompt_ids = ref["prompt_token_ids"];
    int expected_argmax = ref["argmax"];

    qwen3::WeightLoadOptions wopts;
    wopts.safetensors_dir = st;
    wopts.cache_dir = "/tmp/qwen3-weights-test-cache";
    auto w = qwen3::load_qwen3_weights(wopts);
    if (!w) {
        FAIL(w.error().message);
    }

    qwen3::KVCacheParams kp;
    kp.n_layers = w->n_layers;
    kp.n_kv_heads = w->n_kv_heads;
    kp.head_dim = w->head_dim;
    kp.max_seq_len = 4096;
    qwen3::KVCache cache(kp);

    mlx::core::array logits = qwen3::qwen3_forward(prompt_ids, *w, cache, 0);
    mlx::core::array logits_f32 = mlx::core::astype(logits, mlx::core::float32);
    mlx::core::eval(logits_f32);

    int n_vocab = w->vocab_size;
    int last_idx = static_cast<int>(prompt_ids.size()) - 1;
    const float* data = logits_f32.data<float>();
    const float* row = data + static_cast<std::size_t>(last_idx) * static_cast<std::size_t>(n_vocab);

    int argmax = 0;
    float maxv = -1e30f;
    for (int i = 0; i < n_vocab; ++i) {
        if (row[i] > maxv) {
            maxv = row[i];
            argmax = i;
        }
    }
    INFO("expected argmax " << expected_argmax << " got " << argmax << " (max=" << maxv << ")");
    REQUIRE(argmax == expected_argmax);

    std::vector<std::pair<int, float>> all;
    all.reserve(n_vocab);
    for (int i = 0; i < n_vocab; ++i) all.emplace_back(i, row[i]);
    std::partial_sort(all.begin(), all.begin() + 10, all.end(),
                      [](auto& a, auto& b) { return a.second > b.second; });
    auto top10 = ref["top10_logits"];
    std::vector<std::pair<int, float>> ref_pairs;
    for (auto it = top10.begin(); it != top10.end(); ++it) {
        ref_pairs.emplace_back(std::stoi(it.key()), it.value().get<float>());
    }
    std::sort(ref_pairs.begin(), ref_pairs.end(),
              [](auto& a, auto& b) { return a.second > b.second; });

    std::vector<int> our_top5;
    for (int i = 0; i < 5; ++i) our_top5.push_back(all[i].first);
    std::vector<int> ref_top5;
    for (int i = 0; i < 5; ++i) ref_top5.push_back(ref_pairs[i].first);

    int overlap = 0;
    for (int o : our_top5) {
        for (int r : ref_top5) {
            if (o == r) { ++overlap; break; }
        }
    }
    INFO("top5 set overlap with reference: " << overlap << "/5");
    REQUIRE(overlap >= 4);

    float max_diff = 0.0f;
    for (auto& [id, ref_v] : ref_pairs) {
        float diff = std::abs(row[id] - ref_v);
        max_diff = std::max(max_diff, diff);
    }
    INFO("max abs diff on top-10 logits (q4 ref): " << max_diff);
    REQUIRE(max_diff < 1.0f);
}
