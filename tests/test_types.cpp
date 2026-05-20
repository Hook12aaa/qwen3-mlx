#include <catch2/catch_test_macros.hpp>
#include "core/types.h"

TEST_CASE("Result holds value", "[types]") {
    qwen3::Result<int> r = 42;
    REQUIRE(r.has_value());
    REQUIRE(*r == 42);
}

TEST_CASE("Result holds error", "[types]") {
    qwen3::Result<int> r = std::unexpected(qwen3::Error{"fail", 1});
    REQUIRE(!r.has_value());
    REQUIRE(r.error().message == "fail");
}
