#include "tokenizer/chat_template.h"
#include <sstream>

namespace qwen3 {

std::string render_chat(
    const std::vector<ChatMessage>& messages,
    bool add_generation_prompt,
    bool enable_thinking
) {
    std::ostringstream out;
    for (std::size_t i = 0; i < messages.size(); ++i) {
        const auto& m = messages[i];
        bool is_last_user = (m.role == "user" && i == messages.size() - 1);
        std::string content = m.content;
        if (is_last_user && !enable_thinking) {
            content = "/no_think " + content;
        }
        out << "<|im_start|>" << m.role << "\n" << content << "<|im_end|>\n";
    }
    if (add_generation_prompt) {
        out << "<|im_start|>assistant\n";
    }
    return out.str();
}

}
