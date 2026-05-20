#include <fmt/format.h>
#include <iostream>
#include <string>
#include <vector>
#include "core/engine.h"
#include "core/config.h"

static void usage() {
    fmt::print("Usage: qwen3-chat --config <run.json> [--model-target <path>]\n");
}

int main(int argc, char* argv[]) {
    std::string config_path;
    std::string model_target;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&](const char* name) -> std::string {
            if (i + 1 >= argc) { fmt::print(stderr, "missing arg for {}\n", name); std::exit(1); }
            return argv[++i];
        };
        if      (a == "--config")        config_path = next("--config");
        else if (a == "--model-target")  model_target = next("--model-target");
        else if (a == "-h" || a == "--help") { usage(); return 0; }
        else { fmt::print(stderr, "unknown arg: {}\n", a); usage(); return 1; }
    }

    if (config_path.empty()) { usage(); return 1; }

    auto config = qwen3::RunConfig::from_file(config_path);
    if (!config) { fmt::print(stderr, "config error: {}\n", config.error().message); return 1; }
    if (!model_target.empty()) config->model_path_target = model_target;

    fmt::print("Loading model: {}\n", config->model_path_target);
    auto engine = qwen3::Engine::create(*config);
    if (!engine) { fmt::print(stderr, "engine error: {}\n", engine.error().message); return 1; }
    fmt::print("Ready. Type 'quit' to exit.\n\n");

    std::vector<qwen3::ChatMessage> history;
    while (true) {
        fmt::print("You: "); std::fflush(stdout);
        std::string input;
        if (!std::getline(std::cin, input)) break;
        if (input == "quit" || input == "exit") break;
        if (input.empty()) continue;
        history.push_back({"user", input});
        fmt::print("Assistant: "); std::fflush(stdout);
        auto cb = [](std::string_view tok, int32_t) {
            if (tok.empty()) return;
            fmt::print("{}", tok); std::fflush(stdout);
        };
        auto r = (*engine)->generate(history, *config, cb);
        fmt::print("\n");
        if (r) {
            history.push_back({"assistant", r->text});
            fmt::print("[{} toks, {:.1f} tok/s, TTFT {:.0f}ms]\n\n",
                r->tokens_generated, r->speed.tokens_per_sec, r->speed.ttft_ms);
        } else {
            fmt::print("[error: {}]\n\n", r.error().message);
        }
    }
    return 0;
}
