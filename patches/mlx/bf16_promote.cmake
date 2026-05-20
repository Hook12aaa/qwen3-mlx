function(qwen3_patch_bf16_promote MLX_SRC_DIR)
    set(BASE_SIMD "${MLX_SRC_DIR}/mlx/backend/cpu/simd/base_simd.h")
    if(NOT EXISTS "${BASE_SIMD}")
        message(WARNING "qwen3_patch_bf16_promote: base_simd.h not found")
        return()
    endif()
    file(READ "${BASE_SIMD}" CONTENT)

    if(NOT CONTENT MATCHES "mlx_promote_fn")
        set(HELPER "
#ifdef __ARM_FEATURE_BF16
#include <arm_bf16.h>
#endif
#ifdef __ARM_FEATURE_FP16_SCALAR_ARITHMETIC
#include <arm_fp16.h>
#endif
namespace mlx::core::simd {
template <typename T>
struct _mlx_needs_promote {
    static constexpr bool value =
#ifdef __ARM_FEATURE_BF16
        std::is_same_v<T, ::bfloat16_t> ||
#endif
#ifdef __ARM_FEATURE_FP16_SCALAR_ARITHMETIC
        std::is_same_v<T, ::float16_t> ||
#endif
        false;
};

template <typename T, typename Op>
auto mlx_promote_fn(Op&& op, T v) {
    if constexpr (_mlx_needs_promote<T>::value) {
        return static_cast<T>(op(static_cast<float>(v)));
    } else {
        return op(v);
    }
}

template <typename T, typename Op>
auto mlx_promote_fn2(Op&& op, T a, T b) {
    if constexpr (_mlx_needs_promote<T>::value) {
        return static_cast<T>(op(static_cast<float>(a), static_cast<float>(b)));
    } else {
        return op(a, b);
    }
}
} // namespace mlx::core::simd
")

        string(REPLACE "namespace mlx::core::simd {\ntemplate <typename T, int N>\nstruct Simd;"
                       "${HELPER}\nnamespace mlx::core::simd {\ntemplate <typename T, int N>\nstruct Simd;"
                       NEW_CONTENT "${CONTENT}")

        string(REPLACE "#define DEFAULT_UNARY(name, op)    \\
  template <typename T>            \\
  Simd<T, 1> name(Simd<T, 1> in) { \\
    return op(in.value);           \\
  }"
                       "#define DEFAULT_UNARY(name, op)                                 \\
  template <typename T>                                                                 \\
  Simd<T, 1> name(Simd<T, 1> in) {                                                      \\
    if constexpr (_mlx_needs_promote<T>::value) {                                       \\
      return Simd<T, 1>{static_cast<T>(op(static_cast<float>(in.value)))};              \\
    } else {                                                                            \\
      return Simd<T, 1>{op(in.value)};                                                  \\
    }                                                                                   \\
  }"
                       NEW_CONTENT "${NEW_CONTENT}")

        string(REPLACE "return Simd<T, 1>{std::rint(in.value)};"
                       "return Simd<T, 1>{mlx_promote_fn([](auto v){ return std::rint(v); }, in.value)};"
                       NEW_CONTENT "${NEW_CONTENT}")
        string(REPLACE "return Simd<T, 1>{std::log1p(in.value)};"
                       "return Simd<T, 1>{mlx_promote_fn([](auto v){ return std::log1p(v); }, in.value)};"
                       NEW_CONTENT "${NEW_CONTENT}")
        string(REPLACE "return Simd<T, 1>{std::log2(in.value)};"
                       "return Simd<T, 1>{mlx_promote_fn([](auto v){ return std::log2(v); }, in.value)};"
                       NEW_CONTENT "${NEW_CONTENT}")
        string(REPLACE "    r = std::remainder(a, b);"
                       "    r = mlx_promote_fn2([](auto x, auto y){ return std::remainder(x, y); }, a, b);"
                       NEW_CONTENT "${NEW_CONTENT}")
        string(REPLACE "    return std::pow(base, exp);"
                       "    return mlx_promote_fn2([](auto x, auto y){ return std::pow(x, y); }, base, exp);"
                       NEW_CONTENT "${NEW_CONTENT}")
        string(REPLACE "  return std::atan2(a.value, b.value);"
                       "  return mlx_promote_fn2([](auto x, auto y){ return std::atan2(x, y); }, a.value, b.value);"
                       NEW_CONTENT "${NEW_CONTENT}")
        string(REPLACE "  return std::fma(x.value, y.value, Simd<T, 1>(z).value);"
                       "  if constexpr (_mlx_needs_promote<T>::value) {\n    return static_cast<T>(std::fma(static_cast<float>(x.value), static_cast<float>(y.value), static_cast<float>(Simd<T, 1>(z).value)));\n  } else {\n    return std::fma(x.value, y.value, Simd<T, 1>(z).value);\n  }"
                       NEW_CONTENT "${NEW_CONTENT}")

        file(WRITE "${BASE_SIMD}" "${NEW_CONTENT}")
        message(STATUS "qwen3_patch_bf16_promote: patched base_simd.h")
    endif()

    set(SOFTMAX "${MLX_SRC_DIR}/mlx/backend/cpu/softmax.cpp")
    if(EXISTS "${SOFTMAX}")
        file(READ "${SOFTMAX}" SC)
        if(NOT SC MATCHES "qwen3_bf16_softmax_patch")
            string(REPLACE "AccT _exp = std::exp(*current_in_ptr - maximum);"
                           "AccT _exp = static_cast<AccT>(std::exp(static_cast<float>(*current_in_ptr - maximum))); // qwen3_bf16_softmax_patch"
                           SC_NEW "${SC}")
            file(WRITE "${SOFTMAX}" "${SC_NEW}")
            message(STATUS "qwen3_patch_bf16_promote: patched softmax.cpp")
        endif()
    endif()

    set(BIN "${MLX_SRC_DIR}/mlx/backend/cpu/binary.cpp")
    if(EXISTS "${BIN}")
        file(READ "${BIN}" BC)
        if(NOT BC MATCHES "qwen3_bf16_binary_patch")
            string(REPLACE "auto float_op = [](auto x, auto y) {\n      return std::make_pair(std::trunc(x / y), std::fmod(x, y));\n    };"
                           "auto float_op = [](auto x, auto y) { // qwen3_bf16_binary_patch\n      using XT = decltype(x);\n      if constexpr (std::is_same_v<XT, ::bfloat16_t> || std::is_same_v<XT, ::float16_t>) {\n        float xf = static_cast<float>(x), yf = static_cast<float>(y);\n        return std::make_pair(static_cast<XT>(std::trunc(xf / yf)), static_cast<XT>(std::fmod(xf, yf)));\n      } else {\n        return std::make_pair(std::trunc(x / y), std::fmod(x, y));\n      }\n    };"
                           BC_NEW "${BC}")
            file(WRITE "${BIN}" "${BC_NEW}")
            message(STATUS "qwen3_patch_bf16_promote: patched binary.cpp")
        endif()
    endif()

    set(QUANT "${MLX_SRC_DIR}/mlx/backend/cpu/quantized.cpp")
    if(EXISTS "${QUANT}")
        file(READ "${QUANT}" QC)
        if(NOT QC MATCHES "qwen3_bf16_quantized_patch")
            string(REPLACE "scale = std::max(scale, std::abs(w[idx + j]));"
                           "scale = std::max(scale, std::abs(static_cast<float>(w[idx + j]))); // qwen3_bf16_quantized_patch"
                           QC_NEW "${QC}")
            file(WRITE "${QUANT}" "${QC_NEW}")
            message(STATUS "qwen3_patch_bf16_promote: patched quantized.cpp")
        endif()
    endif()
endfunction()
