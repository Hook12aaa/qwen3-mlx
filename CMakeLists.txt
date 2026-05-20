cmake_minimum_required(VERSION 3.24)

if(NOT CMAKE_CXX_COMPILER)
    set(CMAKE_CXX_COMPILER /usr/bin/clang++)
    set(CMAKE_C_COMPILER /usr/bin/clang)
endif()

project(qwen3-mlx VERSION 0.1.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT APPLE)
    message(FATAL_ERROR "qwen3-mlx is Apple Silicon only")
endif()

set(CMAKE_OSX_ARCHITECTURES "arm64")
add_compile_options(-march=native)

include(FetchContent)
include(${CMAKE_SOURCE_DIR}/cmake/PatchMlx.cmake)

set(MLX_BUILD_PYTHON_BINDINGS OFF CACHE BOOL "" FORCE)
set(MLX_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(MLX_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(MLX_BUILD_BENCHMARKS OFF CACHE BOOL "" FORCE)
set(MLX_BUILD_METAL ON CACHE BOOL "" FORCE)

FetchContent_Declare(
    mlx
    GIT_REPOSITORY https://github.com/ml-explore/mlx.git
    GIT_TAG        v0.31.2
)
FetchContent_GetProperties(mlx)
if(NOT mlx_POPULATED)
    FetchContent_Populate(mlx)
endif()
qwen3_patch_mlx("${mlx_SOURCE_DIR}")
if(NOT TARGET mlx)
    add_subdirectory(${mlx_SOURCE_DIR} ${mlx_BINARY_DIR})
endif()

FetchContent_Declare(
    json
    GIT_REPOSITORY https://github.com/nlohmann/json.git
    GIT_TAG        v3.11.3
    GIT_SHALLOW    TRUE
)
FetchContent_MakeAvailable(json)

FetchContent_Declare(
    fmt
    GIT_REPOSITORY https://github.com/fmtlib/fmt.git
    GIT_TAG        10.2.1
    GIT_SHALLOW    TRUE
)
FetchContent_MakeAvailable(fmt)

FetchContent_Declare(
    Catch2
    GIT_REPOSITORY https://github.com/catchorg/Catch2.git
    GIT_TAG        v3.5.2
    GIT_SHALLOW    TRUE
)
FetchContent_MakeAvailable(Catch2)

FetchContent_Declare(
    httplib
    GIT_REPOSITORY https://github.com/yhirose/cpp-httplib.git
    GIT_TAG        v0.18.7
    GIT_SHALLOW    TRUE
)
set(HTTPLIB_COMPILE OFF CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(httplib)

FetchContent_Declare(
    tokenizers_cpp
    GIT_REPOSITORY https://github.com/mlc-ai/tokenizers-cpp.git
    GIT_TAG        acbdc5a27ae01ba74cda756f94da698d40f11dfe
    PATCH_COMMAND  sh -c "sed -i.bak '/fmacro-prefix-map=.*CMAKE_SOURCE_DIR/d' sentencepiece/CMakeLists.txt || true"
)
set(TOKENIZERS_CPP_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(tokenizers_cpp)

add_library(qwen3_core STATIC
    src/core/config.cpp
    src/core/engine.cpp
    src/model/weights.cpp
    src/model/kv_cache.cpp
    src/model/qwen3.cpp
    src/model/streaming_detokenizer.cpp
    src/sampling/sampler.cpp
    src/tokenizer/tokenizer.cpp
    src/tokenizer/chat_template.cpp
)
target_include_directories(qwen3_core PUBLIC src)
target_link_libraries(qwen3_core PUBLIC
    mlx
    nlohmann_json::nlohmann_json
    fmt::fmt
    tokenizers_cpp
)
target_link_libraries(qwen3_core PUBLIC
    "-framework Foundation"
    "-framework Metal"
    "-framework MetalKit"
    "-framework Accelerate"
)

add_library(qwen3_server STATIC
    src/server/sse_writer.cpp
    src/server/openai_protocol.cpp
    src/server/session_manager.cpp
    src/server/http_server.cpp
)
target_include_directories(qwen3_server PUBLIC src)
target_link_libraries(qwen3_server PUBLIC
    qwen3_core
    nlohmann_json::nlohmann_json
    fmt::fmt
    httplib
)

add_executable(qwen3-chat src/main_chat.cpp)
target_link_libraries(qwen3-chat PRIVATE qwen3_core)

add_executable(qwen3-bench src/bench/bench.cpp)
target_link_libraries(qwen3-bench PRIVATE qwen3_core)

add_executable(qwen3-serve src/main_serve.cpp)
target_link_libraries(qwen3-serve PRIVATE qwen3_server)

add_executable(qwen3_tests
    tests/test_types.cpp
    tests/test_config.cpp
    tests/test_tokenizer.cpp
    tests/test_weights.cpp
    tests/test_kv_cache.cpp
    tests/test_qwen3_forward.cpp
    tests/test_sampler.cpp
    tests/test_engine_integration.cpp
    tests/test_streaming_detokenizer.cpp
    tests/test_sse_writer.cpp
    tests/test_openai_protocol.cpp
)
target_link_libraries(qwen3_tests PRIVATE qwen3_core qwen3_server Catch2::Catch2WithMain)

include(CTest)
include(Catch)
catch_discover_tests(qwen3_tests)
