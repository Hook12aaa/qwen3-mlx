#pragma once

#include "tokenizer/tokenizer.h"
#include <cstdint>
#include <string>
#include <vector>

namespace qwen3 {

class StreamingDetokenizer {
public:
    explicit StreamingDetokenizer(Tokenizer& t) : tok_(t) {}

    void reset() {
        ids_.clear();
        last_emitted_bytes_ = 0;
    }

    std::string add_token(int32_t id);

private:
    Tokenizer& tok_;
    std::vector<int32_t> ids_;
    size_t last_emitted_bytes_ = 0;
};

namespace detail {
size_t utf8_safe_end_for_test(const std::string& s);
}

}
