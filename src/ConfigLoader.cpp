#include "ConfigLoader.hpp"
#include <cctype>
#include <fstream>
#include <string>
#include <utility>

namespace llm_console {
namespace {
std::string trim(std::string value) {
    const auto first = value.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) return {};
    return value.substr(first, value.find_last_not_of(" \t\r\n") - first + 1);
}
ConfigLoadResult failure(std::string message) {
    ConfigLoadResult result;
    result.error = llm_core::Error{llm_core::ErrorCode::InvalidConfiguration, std::move(message), std::nullopt};
    return result;
}
} // namespace

ConfigLoadResult load_config(std::istream& input) {
    ConfigLoadResult result;
    std::string line;
    std::size_t line_number = 0;
    while (std::getline(input, line)) {
        ++line_number;
        if (line_number == 1 && line.starts_with("\xEF\xBB\xBF")) line.erase(0, 3);
        line = trim(std::move(line));
        if (line.empty() || line.front() == '#') continue;
        const auto equals = line.find('=');
        if (equals == std::string::npos) return failure("В .env нет '=' в строке " + std::to_string(line_number) + ".");
        auto key = trim(line.substr(0, equals));
        if (key.starts_with("export ")) key = trim(key.substr(7));
        if (key.empty()) return failure("В .env пустое имя переменной в строке " + std::to_string(line_number) + ".");
        auto value = trim(line.substr(equals + 1));
        if (!value.empty() && (value.front() == '\'' || value.front() == '"')) {
            const auto end = value.find(value.front(), 1);
            if (end == std::string::npos) return failure("В .env незакрытая кавычка в строке " + std::to_string(line_number) + ".");
            const auto tail = trim(value.substr(end + 1));
            if (!tail.empty() && tail.front() != '#') return failure("В .env лишний текст после кавычки в строке " + std::to_string(line_number) + ".");
            value = value.substr(1, end - 1);
        } else {
            for (std::size_t i = 0; i < value.size(); ++i) {
                if (value[i] == '#' && (i == 0 || std::isspace(static_cast<unsigned char>(value[i - 1])))) {
                    value = trim(value.substr(0, i));
                    break;
                }
            }
        }
        // Неизвестные ключи допускаются; повторное присваивание использует последнее значение.
        if (key == "API_KEY") result.config.client.api_key = std::move(value);
        else if (key == "BASE_URL") result.config.client.base_url = std::move(value);
        else if (key == "MODEL_NAME") result.config.client.model_name = std::move(value);
        else if (key == "REASONING_EFFORT") {
            result.config.generation.reasoning_effort = value.empty() ? std::nullopt : std::optional<std::string>{std::move(value)};
        }
    }
    if (input.bad() || (input.fail() && !input.eof())) return failure("Не удалось прочитать .env полностью.");
    if (result.config.client.base_url.empty() || result.config.client.model_name.empty()) {
        return failure("В .env нужны непустые BASE_URL и MODEL_NAME; API_KEY для локального сервера необязателен.");
    }
    return result;
}
ConfigLoadResult load_config_file(const std::filesystem::path& path) {
    std::ifstream input(path);
    if (!input) return failure("Не удалось открыть .env. Укажите путь к файлу конфигурации в командной строке.");
    return load_config(input);
}
} // namespace llm_console
