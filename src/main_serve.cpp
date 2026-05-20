#include "core/engine.h"
#include "server/http_server.h"
#include "server/session_manager.h"

#include <fmt/format.h>
#include <cstdlib>
#include <csignal>
#include <string>

using namespace qwen3;

namespace {
HttpServer* g_server = nullptr;
void on_sigint(int) { if (g_server) g_server->stop(); }

struct Args {
    std::string model;
    std::string host = "127.0.0.1";
    int port = 8080;
    int ctx_size = 16384;
    std::string api_key;
};

int parse_args(int argc, char** argv, Args& a) {
    for (int i = 1; i < argc; ++i) {
        std::string k = argv[i];
        auto next = [&](const char* name) -> const char* {
            if (i + 1 >= argc) { fmt::print(stderr, "{} requires a value\n", name); std::exit(2); }
            return argv[++i];
        };
        if (k == "--model")    a.model = next("--model");
        else if (k == "--host") a.host = next("--host");
        else if (k == "--port") a.port = std::atoi(next("--port"));
        else if (k == "--ctx-size") a.ctx_size = std::atoi(next("--ctx-size"));
        else if (k == "--api-key") a.api_key = next("--api-key");
        else if (k == "-h" || k == "--help") {
            fmt::print("usage: qwen3-serve --model <path> [--host 127.0.0.1] [--port 8080] "
                       "[--ctx-size 16384] [--api-key SECRET]\n");
            std::exit(0);
        } else {
            fmt::print(stderr, "unknown flag: {}\n", k);
            return 2;
        }
    }
    if (a.model.empty()) {
        fmt::print(stderr, "--model is required\n");
        return 2;
    }
    return 0;
}
}

int main(int argc, char** argv) {
    Args a;
    if (int rc = parse_args(argc, argv, a)) return rc;

    RunConfig load_cfg;
    load_cfg.model_path_target = a.model;
    load_cfg.ctx_size_target = a.ctx_size;
    auto e = Engine::create(load_cfg);
    if (!e) {
        fmt::print(stderr, "engine load failed: {}\n", e.error().message);
        return 1;
    }

    SessionManager sm(std::move(*e));
    HttpConfig hcfg;
    hcfg.host = a.host;
    hcfg.port = a.port;
    hcfg.api_key = a.api_key;
    hcfg.ctx_size = a.ctx_size;

    HttpServer server(sm, hcfg, a.model);
    g_server = &server;
    std::signal(SIGINT,  on_sigint);
    std::signal(SIGTERM, on_sigint);

    return server.run();
}
