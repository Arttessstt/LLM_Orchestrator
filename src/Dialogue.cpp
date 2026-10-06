#include "Dialogue.hpp"
#include <istream>
#include <ostream>
#include <string>
#include <utility>

namespace llm_console {
namespace {
const llm_core::Message system_message{
    llm_core::Role::System, "You are a helpful assistant. Reply in Russian."};
std::string trim(const std::string& text) {
    const auto begin = text.find_first_not_of(" \t\r\n");
    if (begin == std::string::npos) return {};
    return text.substr(begin, text.find_last_not_of(" \t\r\n") - begin + 1);
}
}

void print_error(std::ostream& output, const llm_core::Error& error) {
    output << "Ошибка [" << llm_core::error_code_name(error.code) << "]";
    if (error.http_status) output << " (HTTP " << *error.http_status << ')';
    output << ": " << error.message << '\n';
}

int run_dialogue(llm_core::IProvider& provider, const llm_core::GenerationConfig& config,
                 std::istream& input, std::ostream& output, std::ostream& errors) {
    std::vector<llm_core::Message> history{system_message};
    output << "Введите сообщение. /clear — очистить историю, /exit — выйти.\n";
    std::string line;
    while (output << "Вы: " << std::flush, std::getline(input, line)) {
        const auto command = trim(line);
        if (command.empty()) continue;
        if (command == "/exit") return 0;
        if (command == "/clear") {
            history = {system_message};
            output << "История очищена.\n";
            continue;
        }
        // История фиксируется только после успешного ответа.
        auto request = history;
        request.push_back({llm_core::Role::User, line});
        output << "Ассистент: " << std::flush;
        const auto response = provider.stream(request, config, [&output](const std::string& chunk) {
            output << chunk << std::flush;
            return static_cast<bool>(output);
        });
        output << '\n';
        if (!response.ok()) {
            print_error(errors, *response.error);
            errors << "Обмен не сохранён. Можно повторить запрос или очистить историю: /clear.\n";
            continue;
        }
        request.push_back({llm_core::Role::Assistant, response.text});
        history = std::move(request);
    }
    if (input.bad() || (input.fail() && !input.eof())) {
        errors << "Не удалось прочитать ввод.\n";
        return 1;
    }
    return 0;
}
} // namespace llm_console
