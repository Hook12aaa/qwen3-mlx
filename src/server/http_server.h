#pragma once

#include "server/session_manager.h"
#include <memory>
#include <string>

namespace qwen3 {

struct HttpConfig {
    std::string host = "127.0.0.1";
    int port = 8080;
    std::string api_key;       // empty = no auth
    int ctx_size = 16384;
};

class HttpServer {
public:
    HttpServer(SessionManager& sm, HttpConfig cfg, std::string model_path_target);
    ~HttpServer();
    int run();
    void stop();
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}
