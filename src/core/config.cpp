#include "core/config.h"
#include <fstream>
#include <sstream>

namespace qwen3 {

using json = nlohmann::json;

static void from_json_opt(const json& j, const char* key, auto& dst) {
    if (j.contains(key)) dst = j.at(key).get<std::decay_t<decltype(dst)>>();
}

Result<RunConfig> RunConfig::from_json(const std::string& s) {
    try {
        json j = json::parse(s);
        RunConfig c;
        from_json_opt(j, "model_path_target", c.model_path_target);
        from_json_opt(j, "ctx_size_target",   c.ctx_size_target);
        from_json_opt(j, "max_tokens",        c.max_tokens);
        from_json_opt(j, "enable_thinking",   c.enable_thinking);
        from_json_opt(j, "stop_sequences",    c.stop_sequences);
        if (j.contains("sampling")) {
            const auto& s2 = j["sampling"];
            from_json_opt(s2, "temperature", c.sampling.temperature);
            from_json_opt(s2, "top_p",       c.sampling.top_p);
            from_json_opt(s2, "top_k",       c.sampling.top_k);
            from_json_opt(s2, "min_p",       c.sampling.min_p);
            from_json_opt(s2, "seed",        c.sampling.seed);
        }
        return c;
    } catch (const std::exception& e) {
        return std::unexpected(Error{std::string("config parse: ") + e.what()});
    }
}

Result<RunConfig> RunConfig::from_file(const std::string& path) {
    std::ifstream f(path);
    if (!f) return std::unexpected(Error{"cannot open " + path});
    std::stringstream ss; ss << f.rdbuf();
    return from_json(ss.str());
}

std::string RunConfig::to_json() const {
    json j;
    j["model_path_target"] = model_path_target;
    j["ctx_size_target"]   = ctx_size_target;
    j["max_tokens"]        = max_tokens;
    j["enable_thinking"]   = enable_thinking;
    j["stop_sequences"]    = stop_sequences;
    j["sampling"] = {
        {"temperature", sampling.temperature}, {"top_p", sampling.top_p},
        {"top_k", sampling.top_k}, {"min_p", sampling.min_p}, {"seed", sampling.seed},
    };
    return j.dump(2);
}

}
