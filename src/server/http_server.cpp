#include "server/http_server.h"
#include "server/openai_protocol.h"
#include "server/sse_writer.h"

#include <httplib.h>
#include <fmt/format.h>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <thread>

namespace qwen3 {

namespace {
int64_t epoch_s() {
    return std::chrono::duration_cast<std::chrono::seconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
}

std::string gen_id() {
    static std::atomic<uint64_t> n{0};
    return fmt::format("chatcmpl-{}", n.fetch_add(1));
}

bool auth_ok(const httplib::Request& req, const std::string& key) {
    if (key.empty()) return true;
    auto h = req.get_header_value("Authorization");
    return h == "Bearer " + key;
}

void add_cors(httplib::Response& res) {
    res.set_header("Access-Control-Allow-Origin", "*");
    res.set_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS");
    res.set_header("Access-Control-Allow-Headers", "Content-Type, Authorization");
}

RunConfig request_to_run_config(const openai::ChatRequest& r, int ctx_size,
                                 const std::string& model_path) {
    RunConfig c;
    c.model_path_target = model_path;
    c.ctx_size_target = ctx_size;
    c.max_tokens = r.max_tokens;
    c.enable_thinking = r.thinking;
    c.stop_sequences = r.stop;
    c.sampling.temperature = r.temperature;
    c.sampling.top_p = r.top_p;
    c.sampling.top_k = r.top_k;
    c.sampling.min_p = r.min_p;
    c.sampling.seed = r.seed;
    return c;
}

std::vector<ChatMessage> request_to_messages(const openai::ChatRequest& r) {
    std::vector<ChatMessage> out;
    for (const auto& m : r.messages) out.push_back({m.role, m.content});
    return out;
}
}

struct HttpServer::Impl {
    SessionManager& sm;
    HttpConfig cfg;
    httplib::Server svr;
    std::string model_path_target;

    Impl(SessionManager& s, HttpConfig c) : sm(s), cfg(std::move(c)) {
        svr.Options(R"(.*)", [&](const httplib::Request&, httplib::Response& res) {
            add_cors(res);
            res.status = 204;
        });

        svr.Get("/health", [&](const httplib::Request&, httplib::Response& res) {
            add_cors(res);
            res.set_content(R"({"status":"ok"})", "application/json");
        });

        svr.Get("/v1/models", [&](const httplib::Request& req, httplib::Response& res) {
            add_cors(res);
            if (!auth_ok(req, cfg.api_key)) {
                res.status = 401;
                res.set_content(openai::build_error(401, "auth_error", "", "invalid api key"),
                                "application/json");
                return;
            }
            std::string body = R"({"object":"list","data":[{"id":"qwen3-4b","object":"model","created":0,"owned_by":"local"}]})";
            res.set_content(body, "application/json");
        });

        svr.Post("/v1/chat/completions", [&](const httplib::Request& req, httplib::Response& res) {
            handle_chat(req, res);
        });
    }

    void handle_chat(const httplib::Request& req, httplib::Response& res) {
        add_cors(res);
        if (!auth_ok(req, cfg.api_key)) {
            res.status = 401;
            res.set_content(openai::build_error(401, "auth_error", "", "invalid api key"),
                            "application/json");
            return;
        }

        auto parsed = openai::parse_chat_request(req.body);
        if (!parsed.ok()) {
            res.status = 400;
            res.set_content(openai::build_error(400, parsed.error_type,
                                                 parsed.error_param, parsed.error_message),
                            "application/json");
            return;
        }

        if (!sm.try_acquire()) {
            res.status = 429;
            res.set_header("Retry-After", "1");
            res.set_content(openai::build_error(429, "rate_limit_error", "",
                                                "server is busy with another request"),
                            "application/json");
            return;
        }

        if (parsed.req.stream) {
            handle_stream(parsed.req, res);
            // NOTE: streaming path releases sm inside the chunked-content-provider's
            // terminal branches, because that lambda runs asynchronously in httplib's
            // worker thread AFTER this function returns.
        } else {
            handle_non_stream(parsed.req, res);
            sm.release();
        }
    }

    void handle_stream(const openai::ChatRequest& req, httplib::Response& res) {
        const std::string id = gen_id();
        const int64_t created = epoch_s();
        const std::string model = "qwen3-4b";

        struct Buf {
            std::deque<std::string> q;
            std::mutex m;
            std::condition_variable cv;
            bool done = false;
        };
        auto buf = std::make_shared<Buf>();

        std::thread worker([this, req, id, created, model, buf]() {
            auto cb = [&](std::string_view piece, int32_t) {
                if (piece.empty()) return;
                std::string chunk = openai::build_stream_chunk(id, model, created, piece, "", "");
                std::string framed;
                sse::write_data(framed, chunk);
                {
                    std::lock_guard<std::mutex> g(buf->m);
                    buf->q.push_back(std::move(framed));
                }
                buf->cv.notify_one();
            };
            RunConfig rc = request_to_run_config(req, cfg.ctx_size, model_path_target);
            auto msgs = request_to_messages(req);
            auto r = sm.engine().generate(msgs, rc, cb, sm.cancel_flag());

            std::string final_reason = "stop";
            if (r) {
                final_reason = r->finish_reason.empty() ? "stop" : r->finish_reason;
            } else {
                final_reason = "error";
            }
            std::string tail = openai::build_stream_chunk(id, model, created, "", "", final_reason);
            std::string framed;
            sse::write_data(framed, tail);
            sse::write_done(framed);
            {
                std::lock_guard<std::mutex> g(buf->m);
                buf->q.push_back(std::move(framed));
                buf->done = true;
            }
            buf->cv.notify_one();
        });
        worker.detach();

        std::string initial;
        sse::write_data(initial, openai::build_stream_chunk(id, model, created, "", "", ""));

        res.set_chunked_content_provider(
            "text/event-stream",
            [buf, sm_ref = &sm, initial](size_t /*offset*/, httplib::DataSink& sink) {
                if (!initial.empty()) {
                    if (!sink.write(initial.data(), initial.size())) {
                        sm_ref->signal_cancel();
                        sm_ref->release();
                        return false;
                    }
                }
                while (true) {
                    std::unique_lock<std::mutex> g(buf->m);
                    buf->cv.wait(g, [&]{ return !buf->q.empty() || buf->done; });
                    while (!buf->q.empty()) {
                        auto s = std::move(buf->q.front());
                        buf->q.pop_front();
                        g.unlock();
                        if (!sink.write(s.data(), s.size())) {
                            sm_ref->signal_cancel();
                            sm_ref->release();
                            return false;
                        }
                        g.lock();
                    }
                    if (buf->done) {
                        sink.done();
                        sm_ref->release();
                        return true;
                    }
                }
            });
    }

    void handle_non_stream(const openai::ChatRequest& req, httplib::Response& res) {
        const std::string id = gen_id();
        const int64_t created = epoch_s();
        const std::string model = "qwen3-4b";

        RunConfig rc = request_to_run_config(req, cfg.ctx_size, model_path_target);
        auto msgs = request_to_messages(req);
        auto r = sm.engine().generate(msgs, rc, nullptr, sm.cancel_flag());

        if (!r) {
            res.status = 500;
            res.set_content(openai::build_error(500, "server_error", "", r.error().message),
                            "application/json");
            return;
        }
        std::string reason = r->finish_reason.empty() ? "stop" : r->finish_reason;
        std::string body = openai::build_full_response(
            id, model, created, r->text, r->thinking, reason,
            /*prompt_tokens=*/0, r->tokens_generated);
        res.set_content(body, "application/json");
    }
};

HttpServer::HttpServer(SessionManager& sm, HttpConfig cfg, std::string mpt)
    : impl_(std::make_unique<Impl>(sm, std::move(cfg))) {
    impl_->model_path_target = std::move(mpt);
}
HttpServer::~HttpServer() = default;

int HttpServer::run() {
    fmt::print("listening on http://{}:{}\n", impl_->cfg.host, impl_->cfg.port);
    if (!impl_->svr.listen(impl_->cfg.host, impl_->cfg.port)) {
        fmt::print(stderr, "bind failed\n");
        return 1;
    }
    return 0;
}

void HttpServer::stop() { impl_->svr.stop(); }

}
