#pragma once
#include "Error.hpp"
#include <string>
#include <vector>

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
        Assistant
    };

    // Структура сообщения
    struct Message {
        Role role;
        std::string content;
    };

    // Унифицированный ответ
    struct Response {
        std::string text;
        int prompt_tokens = 0;
        int completion_tokens = 0;
        std::string model_name;
        std::optional<Error> error;

        [[nodiscard]] bool ok() const noexcept { return !error.has_value(); }
    };

} // namespace llm_core
