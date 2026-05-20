#include <catch2/catch_test_macros.hpp>
#include <filesystem>
#include "model/streaming_detokenizer.h"
#include "tokenizer/tokenizer.h"

namespace fs = std::filesystem;

static qwen3::Tokenizer make_tok() {
    fs::path p = "tests/fixtures/tokenizer.json";
    auto t = qwen3::Tokenizer::from_file(p.string());
    REQUIRE(t);
    return std::move(*t);
}

TEST_CASE("StreamingDetokenizer emits ASCII per token", "[detokenizer]") {
    auto tok = make_tok();
    qwen3::StreamingDetokenizer det(tok);
    std::vector<int32_t> ids = tok.encode("Hello world.");
    std::string accum;
    for (int32_t id : ids) accum += det.add_token(id);
    REQUIRE(accum == "Hello world.");
}

TEST_CASE("StreamingDetokenizer emits no replacement chars for CJK", "[detokenizer]") {
    auto tok = make_tok();
    qwen3::StreamingDetokenizer det(tok);
    const std::string cjk = "你好世界";
    std::vector<int32_t> ids = tok.encode(cjk);
    std::string accum;
    for (int32_t id : ids) accum += det.add_token(id);
    REQUIRE(accum.find("\xef\xbf\xbd") == std::string::npos);
    REQUIRE(accum == cjk);
}

TEST_CASE("StreamingDetokenizer emits no replacement chars for emoji", "[detokenizer]") {
    auto tok = make_tok();
    qwen3::StreamingDetokenizer det(tok);
    const std::string emoji = "Hello 🎉🌍";
    std::vector<int32_t> ids = tok.encode(emoji);
    std::string accum;
    for (int32_t id : ids) accum += det.add_token(id);
    REQUIRE(accum.find("\xef\xbf\xbd") == std::string::npos);
    REQUIRE(accum == emoji);
}

TEST_CASE("StreamingDetokenizer reset clears state", "[detokenizer]") {
    auto tok = make_tok();
    qwen3::StreamingDetokenizer det(tok);
    for (int32_t id : tok.encode("first")) det.add_token(id);
    det.reset();
    std::vector<int32_t> ids = tok.encode("Hi");
    std::string accum;
    for (int32_t id : ids) accum += det.add_token(id);
    REQUIRE(accum == "Hi");
}

TEST_CASE("StreamingDetokenizer buffers mid-multibyte then commits", "[detokenizer]") {
    auto tok = make_tok();
    qwen3::StreamingDetokenizer det(tok);
    const std::string cjk = "你好世界和平友谊";
    std::vector<int32_t> ids = tok.encode(cjk);
    REQUIRE(ids.size() >= 2);
    std::string accum;
    for (int32_t id : ids) {
        std::string out = det.add_token(id);
        accum += out;
        REQUIRE(accum.find("\xef\xbf\xbd") == std::string::npos);
    }
    REQUIRE(accum == cjk);
}

TEST_CASE("utf8_safe_end trims only scanned continuation bytes", "[detokenizer]") {
    using qwen3::detail::utf8_safe_end_for_test;

    REQUIRE(utf8_safe_end_for_test("") == 0);
    REQUIRE(utf8_safe_end_for_test("hello") == 5);

    std::string single_stray;
    single_stray.push_back('a');
    single_stray.push_back('b');
    single_stray.push_back('c');
    single_stray.push_back('d');
    single_stray.push_back('e');
    single_stray.push_back(static_cast<char>(0x80));
    REQUIRE(utf8_safe_end_for_test(single_stray) == 5);

    std::string four_continuations;
    four_continuations.push_back('x');
    four_continuations.push_back('y');
    four_continuations.push_back(static_cast<char>(0x80));
    four_continuations.push_back(static_cast<char>(0x81));
    four_continuations.push_back(static_cast<char>(0x82));
    four_continuations.push_back(static_cast<char>(0x83));
    REQUIRE(utf8_safe_end_for_test(four_continuations) == 2);

    std::string complete_3byte = std::string("hi") + "\xe4\xbd\xa0";
    REQUIRE(utf8_safe_end_for_test(complete_3byte) == complete_3byte.size());

    std::string partial_3byte = std::string("hi") + "\xe4\xbd";
    REQUIRE(utf8_safe_end_for_test(partial_3byte) == 2);

    std::string with_replacement = std::string("ok") + "\xef\xbf\xbd";
    REQUIRE(utf8_safe_end_for_test(with_replacement) == 2);
}
