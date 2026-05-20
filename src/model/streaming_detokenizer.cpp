#include "model/streaming_detokenizer.h"

#include <algorithm>

namespace qwen3 {

namespace {

// Trims trailing partial UTF-8 sequences and U+FFFD replacement chars so
// streaming output never emits broken codepoints.
size_t utf8_safe_end_impl(const std::string& s) {
    size_t n = s.size();
    if (n == 0) return 0;
    size_t end = n;
    size_t back = std::min<size_t>(end, 4);
    size_t run = 0;
    for (size_t i = 0; i < back; ++i) {
        unsigned char c = static_cast<unsigned char>(s[end - 1 - i]);
        if ((c & 0x80) == 0) {
            end = end - run;
            break;
        }
        if ((c & 0xC0) == 0xC0) {
            int needed = 0;
            if ((c & 0xE0) == 0xC0) needed = 2;
            else if ((c & 0xF0) == 0xE0) needed = 3;
            else if ((c & 0xF8) == 0xF0) needed = 4;
            if (static_cast<int>(run + 1) < needed) {
                end = end - (run + 1);
            }
            break;
        }
        ++run;
        if (i + 1 == back) {
            // No lead byte within the last 4 bytes: stray continuations from
            // a sequence whose lead is outside our scan window; trim only
            // what we saw, not a blind 4.
            end = end - run;
        }
    }
    while (end >= 3 &&
           static_cast<unsigned char>(s[end - 3]) == 0xEF &&
           static_cast<unsigned char>(s[end - 2]) == 0xBF &&
           static_cast<unsigned char>(s[end - 1]) == 0xBD) {
        end -= 3;
    }
    return end;
}

} // namespace

namespace detail {
size_t utf8_safe_end_for_test(const std::string& s) {
    return utf8_safe_end_impl(s);
}
} // namespace detail

std::string StreamingDetokenizer::add_token(int32_t id) {
    ids_.push_back(id);
    std::string full = tok_.decode(ids_);
    size_t safe = utf8_safe_end_impl(full);
    if (safe <= last_emitted_bytes_) return "";
    std::string out = full.substr(last_emitted_bytes_, safe - last_emitted_bytes_);
    last_emitted_bytes_ = safe;
    return out;
}

}
