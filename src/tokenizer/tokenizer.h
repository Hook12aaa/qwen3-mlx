#pragma once

#include "core/types.h"
#include <string>
#include <vector>
#include <memory>
#include <cstdint>

namespace qwen3 {

class Tokenizer {
public:
    static Result<Tokenizer> from_file(const std::string& tokenizer_json_path);

    Tokenizer(Tokenizer&&) noexcept;
    Tokenizer& operator=(Tokenizer&&) noexcept;
    ~Tokenizer();

    std::vector<int32_t> encode(const std::string& text) const;
    std::string decode(const std::vector<int32_t>& ids) const;
    std::string id_to_piece(int32_t id) const;

    int32_t think_open_id() const { return think_open_id_; }
    int32_t think_close_id() const { return think_close_id_; }
    int32_t eos_id() const;

private:
    Tokenizer();
    struct Impl;
    std::unique_ptr<Impl> impl_;
    int32_t think_open_id_{-1};
    int32_t think_close_id_{-1};
};

}
