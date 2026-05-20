#include <catch2/catch_test_macros.hpp>
#include "server/sse_writer.h"

TEST_CASE("SSE writer frames a chunk", "[sse]") {
    std::string out;
    qwen3::sse::write_data(out, R"({"hello":"world"})");
    REQUIRE(out == "data: {\"hello\":\"world\"}\n\n");
}

TEST_CASE("SSE writer emits DONE terminator", "[sse]") {
    std::string out;
    qwen3::sse::write_done(out);
    REQUIRE(out == "data: [DONE]\n\n");
}

TEST_CASE("SSE writer escapes newlines in JSON payload", "[sse]") {
    std::string out;
    qwen3::sse::write_data(out, "line1\nline2");
    REQUIRE(out == "data: line1\ndata: line2\n\n");
}
