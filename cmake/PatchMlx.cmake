function(qwen3_patch_mlx MLX_SRC_DIR)
    set(MARKER "${MLX_SRC_DIR}/.qwen3_mlx_patches_applied")
    if(EXISTS "${MARKER}")
        message(STATUS "qwen3_patch_mlx: patches already applied, skipping")
        return()
    endif()

    set(COMPILED_H "${MLX_SRC_DIR}/mlx/backend/common/compiled.h")
    if(EXISTS "${COMPILED_H}")
        file(READ "${COMPILED_H}" CONTENT)
        if(NOT CONTENT MATCHES "mlx/utils.h")
            string(REPLACE "#include \"mlx/primitives.h\""
                           "#include \"mlx/primitives.h\"\n#include \"mlx/utils.h\""
                           NEW_CONTENT "${CONTENT}")
            file(WRITE "${COMPILED_H}" "${NEW_CONTENT}")
            message(STATUS "qwen3_patch_mlx: patched compiled.h for bf16 ostream")
        endif()
    endif()

    include("${CMAKE_SOURCE_DIR}/patches/mlx/bf16_promote.cmake")
    qwen3_patch_bf16_promote("${MLX_SRC_DIR}")

    include("${CMAKE_SOURCE_DIR}/patches/mlx/space_safe_preamble.cmake")
    qwen3_patch_space_safe_preamble("${MLX_SRC_DIR}")

    file(WRITE "${MARKER}" "qwen3 mlx patches applied\n")
endfunction()
