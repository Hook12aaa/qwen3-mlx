#include "tokenizer/tokenizer.h"
#include <tokenizers_cpp.h>
#include <fstream>
#include <sstream>

namespace qwen3 {

struct Tokenizer::Impl {
    std::unique_ptr<tokenizers::Tokenizer> tok;
};

Tokenizer::Tokenizer() = default;
Tokenizer::~Tokenizer() = default;
Tokenizer::Tokenizer(Tokenizer&&) noexcept = default;
Tokenizer& Tokenizer::operator=(Tokenizer&&) noexcept = default;

Result<Tokenizer> Tokenizer::from_file(const std::string& path) {
    std::ifstream f(path);
    if (!f) return std::unexpected(Error{"cannot open " + path});
    std::stringstream ss; ss << f.rdbuf();

    Tokenizer t;
    t.impl_ = std::make_unique<Impl>();
    t.impl_->tok = tokenizers::Tokenizer::FromBlobJSON(ss.str());
    if (!t.impl_->tok) return std::unexpected(Error{"tokenizer load failed"});
    t.think_open_id_ = t.impl_->tok->TokenToId("<think>");
    t.think_close_id_ = t.impl_->tok->TokenToId("</think>");
    return t;
}

std::vector<int32_t> Tokenizer::encode(const std::string& text) const {
    return impl_->tok->Encode(text);
}

std::string Tokenizer::decode(const std::vector<int32_t>& ids) const {
    return impl_->tok->Decode(ids);
}

std::string Tokenizer::id_to_piece(int32_t id) const {
    return impl_->tok->IdToToken(id);
}

int32_t Tokenizer::eos_id() const {
    return impl_->tok->TokenToId("<|im_end|>");
}

}
