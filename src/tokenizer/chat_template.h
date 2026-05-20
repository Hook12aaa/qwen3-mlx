#pragma once

#include "core/types.h"
#include <string>
#include <vector>

namespace qwen3 {

std::string render_chat(
    const std::vector<ChatMessage>& messages,
    bool add_generation_prompt,
    bool enable_thinking
);

}
