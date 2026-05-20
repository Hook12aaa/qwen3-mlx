#include <fmt/format.h>
#include <nlohmann/json.hpp>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <vector>
#include <string>
#include "core/engine.h"
#include "core/config.h"

namespace fs = std::filesystem;
using clk = std::chrono::steady_clock;

struct PromptCase {
    std::string bucket;
    std::string name;
    std::string text;
};

static std::vector<PromptCase> load_prompts(const fs::path& root) {
    std::vector<PromptCase> out;
    for (const auto& bucket : {"code", "prose", "reasoning"}) {
        fs::path dir = root / bucket;
        if (!fs::exists(dir)) continue;
        std::vector<fs::path> files;
        for (auto& e : fs::directory_iterator(dir)) {
            if (e.path().extension() == ".txt") files.push_back(e.path());
        }
        std::sort(files.begin(), files.end());
        for (auto& f : files) {
            std::ifstream ifs(f);
            std::stringstream ss; ss << ifs.rdbuf();
            out.push_back({bucket, f.stem().string(), ss.str()});
        }
    }
    return out;
}

int main(int argc, char* argv[]) {
    std::string config_path;
    std::string prompts_dir = "bench/prompts";
    std::string results_path;
    int max_tokens = 256;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&](const char* name) -> std::string {
            if (i + 1 >= argc) { fmt::print(stderr, "missing arg for {}\n", name); std::exit(1); }
            return argv[++i];
        };
        if      (a == "--config")     config_path = next("--config");
        else if (a == "--prompts")    prompts_dir = next("--prompts");
        else if (a == "--results")    results_path = next("--results");
        else if (a == "--max-tokens") max_tokens = std::stoi(next("--max-tokens"));
    }
    if (config_path.empty()) {
        fmt::print(stderr, "Usage: qwen3-bench --config <run.json> "
            "[--prompts <dir>] [--results <out.json>] [--max-tokens N]\n");
        return 1;
    }

    auto cfg_r = qwen3::RunConfig::from_file(config_path);
    if (!cfg_r) { fmt::print(stderr, "config: {}\n", cfg_r.error().message); return 1; }
    auto cfg = *cfg_r;
    cfg.max_tokens = max_tokens;

    auto eng_r = qwen3::Engine::create(cfg);
    if (!eng_r) { fmt::print(stderr, "engine: {}\n", eng_r.error().message); return 1; }
    auto& engine = *eng_r;

    auto prompts = load_prompts(prompts_dir);
    fmt::print("Loaded {} prompts. Max tokens per run: {}.\n", prompts.size(), max_tokens);

    nlohmann::json results = nlohmann::json::array();
    for (const auto& p : prompts) {
        std::vector<qwen3::ChatMessage> msgs = {{"user", p.text}};
        auto t0 = clk::now();
        auto r = engine->generate(msgs, cfg);
        auto t1 = clk::now();
        if (!r) { fmt::print("[{}/{}] ERROR {}\n", p.bucket, p.name, r.error().message); continue; }
        double wall_s = std::chrono::duration<double>(t1 - t0).count();
        double tok_s  = r->speed.tokens_per_sec;
        fmt::print("[{}/{}] {} toks in {:.2f}s = {:.1f} tok/s, TTFT {:.0f}ms\n",
            p.bucket, p.name, r->tokens_generated, wall_s, tok_s, r->speed.ttft_ms);
        results.push_back({
            {"bucket", p.bucket}, {"name", p.name},
            {"tokens", r->tokens_generated},
            {"wall_s", wall_s},
            {"tok_per_s", r->speed.tokens_per_sec},
            {"ttft_ms", r->speed.ttft_ms},
        });
    }

    if (!results_path.empty()) {
        std::ofstream out(results_path);
        out << results.dump(2);
        fmt::print("Wrote {}.\n", results_path);
    }
    return 0;
}
