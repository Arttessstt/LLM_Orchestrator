#pragma once
#include "Error.hpp"
#include "json.hpp"
#include <string>
#include <vector>
#include <optional>

namespace llm_core {

    // Библиотека получает значения напрямую и не читает файлы или переменные среды.
    struct ClientConfig {
        std::string api_key;
        std::string base_url;
        std::string model_name;
    };

    // Строго типизированные роли
    enum class Role {
        System,
        User,
        Assistant,
        Tool
    };

    struct ToolCall {
        std::string id;
        std::string name;
        std::string arguments_json;
    };

    // Структура сообщения
    struct Message {
        Role role;
        std::optional<std::string> content;
        std::vector<ToolCall> tool_calls;
        std::optional<std::string> tool_call_id;
    };

    // Настройки генерации
    struct GenerationConfig {
        float temperature = 0.7f;
        int max_tokens = 1024;
        std::optional<float> top_p = std::nullopt;
        std::vector<std::string> stop_sequences;
        // Передаётся только при явном задании; поддержка зависит от сервера.
        std::optional<std::string> reasoning_effort = std::nullopt;
        nlohmann::json tools = nlohmann::json::array();
    };

    // Унифицированный ответ
    struct Response {
        std::string text;
        int prompt_tokens = 0;
        int completion_tokens = 0;
        std::string model_name;
        std::optional<Error> error;
        std::optional<Message> assistant_message;

        [[nodiscard]] bool ok() const noexcept { return !error.has_value(); }
    };

} // namespace llm_core
