#include <catch2/catch_test_macros.hpp>
#include <nlohmann/json.hpp>
#include <fstream>
#include "tokenizer/tokenizer.h"

static nlohmann::json load_reference() {
    std::ifstream f("tests/fixtures/tokenizer_reference.json");
    REQUIRE(f);
    nlohmann::json j;
    f >> j;
    return j;
}

TEST_CASE("Tokenizer round-trips all bench prompts identically to HF reference") {
    auto tok_r = qwen3::Tokenizer::from_file("tests/fixtures/tokenizer.json");
    REQUIRE(tok_r);
    auto& tok = *tok_r;

    auto ref = load_reference();
    for (auto it = ref.begin(); it != ref.end(); ++it) {
        std::string name = it.key();
        std::string text = it.value()["text"].get<std::string>();
        std::vector<int32_t> expected = it.value()["ids"].get<std::vector<int32_t>>();

        auto actual = tok.encode(text);
        CAPTURE(name);
        REQUIRE(actual == expected);
    }
}

TEST_CASE("Tokenizer decode round-trips text") {
    auto tok_r = qwen3::Tokenizer::from_file("tests/fixtures/tokenizer.json");
    REQUIRE(tok_r);
    auto& tok = *tok_r;

    std::string input = "Hello, world!";
    auto ids = tok.encode(input);
    auto decoded = tok.decode(ids);
    REQUIRE(decoded == input);
}

TEST_CASE("Tokenizer exposes Qwen3 special token IDs") {
    auto tok_r = qwen3::Tokenizer::from_file("tests/fixtures/tokenizer.json");
    REQUIRE(tok_r);
    auto& tok = *tok_r;

    REQUIRE(tok.think_open_id() == 151667);
    REQUIRE(tok.think_close_id() == 151668);
    REQUIRE(tok.eos_id() > 0);
}

#include "tokenizer/chat_template.h"

TEST_CASE("Chat template renders single user turn correctly") {
    std::vector<qwen3::ChatMessage> msgs = {{"user", "hi"}};
    auto rendered = qwen3::render_chat(msgs, true, true);
    REQUIRE(rendered == "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n");
}

TEST_CASE("Chat template prepends /no_think when thinking disabled") {
    std::vector<qwen3::ChatMessage> msgs = {{"user", "explain X"}};
    auto rendered = qwen3::render_chat(msgs, true, false);
    REQUIRE(rendered.find("/no_think explain X") != std::string::npos);
}

TEST_CASE("Chat template handles multi-turn") {
    std::vector<qwen3::ChatMessage> msgs = {
        {"user", "1"}, {"assistant", "one"}, {"user", "2"}
    };
    auto rendered = qwen3::render_chat(msgs, true, true);
    REQUIRE(rendered.find("<|im_start|>user\n1<|im_end|>") != std::string::npos);
    REQUIRE(rendered.find("<|im_start|>assistant\none<|im_end|>") != std::string::npos);
    REQUIRE(rendered.find("<|im_start|>user\n2<|im_end|>") != std::string::npos);
}
