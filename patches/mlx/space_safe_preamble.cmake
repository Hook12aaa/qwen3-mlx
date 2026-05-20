function(qwen3_patch_space_safe_preamble MLX_SRC_DIR)
    set(SCRIPT "${MLX_SRC_DIR}/mlx/backend/metal/make_compiled_preamble.sh")
    if(NOT EXISTS "${SCRIPT}")
        return()
    endif()
    file(READ "${SCRIPT}" SC)
    if(SC MATCHES "qwen3_space_safe")
        return()
    endif()

    set(NEW_SCRIPT "#!/bin/bash
# qwen3_space_safe replacement of original preamble script
OUTPUT_DIR=$1
CC=$2
SRC_DIR=$3
SRC_FILE=$4
CFLAGS=$5
SRC_NAME=$(basename -- \"\${SRC_FILE}\")
JIT_INCLUDES=\${SRC_DIR}/mlx/backend/metal/kernels/jit
INPUT_FILE=\${SRC_DIR}/mlx/backend/metal/kernels/\${SRC_FILE}.h
OUTPUT_FILE=\${OUTPUT_DIR}/\${SRC_NAME}.cpp

mkdir -p \"\$OUTPUT_DIR\"

CCC=(xcrun -sdk macosx metal -x metal)
HDRS=$(\"\${CCC[@]}\" -I\"\$SRC_DIR\" -I\"\$JIT_INCLUDES\" -DMLX_METAL_JIT -E -P -CC -C -H \"\$INPUT_FILE\" \$CFLAGS -w 2>&1 1>/dev/null)

declare -a HDRS_DEPTHS=()
declare -a HDRS_PATHS=()
while IFS= read -r line; do
    [ -z \"\$line\" ] && continue
    case \"\$line\" in
        Xcode*) continue;;
        */Xcode*) continue;;
    esac
    depth=\"\${line%%[! .]*}\"
    case \"\$depth\" in
        \"\"|\"\${line}\") continue;;
    esac
    [ \"\${depth: -1}\" = \" \" ] && depth=\"\${depth% }\"
    path=\"\${line#\${depth} }\"
    HDRS_DEPTHS+=(\"\$depth\")
    HDRS_PATHS+=(\"\$path\")
done <<< \"\$HDRS\"

length=\${#HDRS_DEPTHS[@]}
HDRS_DEPTHS+=(\"\")

declare -a HDRS_STACK=()
declare -a HDRS_SORTED=()

for ((i=0; i<\${length}; i++)); do
    header=\"\${HDRS_PATHS[\$i]#\$SRC_DIR/}\"
    str_this=\"\${HDRS_DEPTHS[\$i]}\"
    str_next=\"\${HDRS_DEPTHS[\$((i+1))]}\"
    depth_this=\${#str_this}
    depth_next=\${#str_next}
    if [ \$depth_next -gt \$depth_this ]; then
        HDRS_STACK=(\"\$header\" \"\${HDRS_STACK[@]}\")
    else
        HDRS_SORTED+=(\"\$header\")
        pop_len=\$((depth_this - depth_next))
        for ((p=0; p<\$pop_len && \${#HDRS_STACK[@]}>0; p++)); do
            HDRS_SORTED+=(\"\${HDRS_STACK[0]}\")
            HDRS_STACK=(\"\${HDRS_STACK[@]:1}\")
        done
    fi
done

HDRS_SORTED+=(\"\${INPUT_FILE#\$SRC_DIR/}\")

CONTENT_FILE=\$(mktemp)
{
    echo \"// Copyright © 2025 Apple Inc.\"
    echo \"\"
    echo \"// Auto generated source for \${INPUT_FILE#\$SRC_DIR/}\"
    echo \"\"
    for header in \"\${HDRS_SORTED[@]}\"; do
        echo \"///////////////////////////////////////////////////////////////////////////////\"
        echo \"// Contents from \\\"\${header}\\\"\"
        echo \"///////////////////////////////////////////////////////////////////////////////\"
        echo \"\"
        echo \"#line 1 \\\"\${header}\\\"\"
        grep -h -v -G -e '#include \".*.h\"' -e '#pragma once' \"\${SRC_DIR}/\${header}\" || true
        echo \"\"
    done
    echo \"///////////////////////////////////////////////////////////////////////////////\"
} > \"\$CONTENT_FILE\"

{
    echo \"namespace mlx::core::metal {\"
    echo \"\"
    echo \"const char* \$SRC_NAME() {\"
    echo \"  return R\\\"preamble(\"
    cat \"\$CONTENT_FILE\"
    echo \")preamble\\\";\"
    echo \"}\"
    echo \"\"
    echo \"} // namespace mlx::core::metal\"
} > \"\$OUTPUT_FILE\"

rm -f \"\$CONTENT_FILE\"
")

    file(WRITE "${SCRIPT}" "${NEW_SCRIPT}")
    execute_process(COMMAND chmod +x "${SCRIPT}")
    message(STATUS "qwen3_patch_space_safe_preamble: rewrote make_compiled_preamble.sh")
endfunction()
