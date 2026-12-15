#include "Dialogue.hpp"
#include <istream>
#include <ostream>
#include <string>
#include <utility>
#include <vector>

namespace llm_console {
namespace {
const llm_core::Message system_message{llm_core::Role::System, "Отвечай по-русски"};

std::string trim(const std::string& text) {
    const auto begin = text.find_first_not_of(" \t\r\n");
    if (begin == std::string::npos) return {};
    return text.substr(begin, text.find_last_not_of(" \t\r\n") - begin + 1);
}

bool writable(std::ostream& stream) { return static_cast<bool>(stream); }

template<class Fn> bool write_safely(std::ostream& stream, Fn&& fn) {
    try { fn(); } catch (const std::ios_base::failure&) { return false; }
    return writable(stream);
}
} // namespace

void print_error(std::ostream& output, const llm_core::Error& error) {
    output << "Ошибка [" << llm_core::error_code_name(error.code) << "]";
    if (error.http_status) output << " (HTTP " << *error.http_status << ')';
    output << ": " << error.message << '\n';
}

int run_dialogue(llm_providers::CloudProvider& provider,
                 std::istream& input, std::ostream& output, std::ostream& errors) {
    std::vector<llm_core::Message> history{system_message};
    if (!write_safely(output, [&] {
            output << "Введите сообщение. /clear — очистить историю, /exit — выйти.\n";
        }) || !writable(errors)) return 1;

    std::string line;
    while (true) {
        if (!write_safely(output, [&] { output << "Вы: " << std::flush; })) return 1;
        const bool got_line = static_cast<bool>(std::getline(input, line));
        if (!writable(output) || !writable(errors)) return 1;
        if (!got_line) {
            if (input.bad() || (input.fail() && !input.eof())) {
                if (!write_safely(errors, [&] { errors << "Не удалось прочитать ввод.\n"; })) return 1;
                return 1;
            }
            return writable(errors) ? 0 : 1;
        }

        const auto command = trim(line);
        if (command.empty()) continue;
        if (command == "/exit") return 0;
        if (command == "/clear") {
            history = {system_message};
            if (!write_safely(output, [&] { output << "История очищена.\n"; })) return 1;
            continue;
        }

        if (!write_safely(errors, [&] { errors.flush(); })) return 1;
        auto request = history;
        request.push_back({llm_core::Role::User, line});
        if (!write_safely(output, [&] { output << "Ассистент: " << std::flush; })) return 1;
        bool output_failed = false;
        auto response = provider.stream(request, [&output, &output_failed](const std::string& chunk) {
            if (!write_safely(output, [&] { output << chunk << std::flush; })) output_failed = true;
        });
        if (output_failed) return 1;
        if (!write_safely(output, [&] { output << '\n'; })) return 1;
        if (!response.ok()) {
            if (!write_safely(errors, [&] {
                print_error(errors, *response.error);
                errors << "Обмен не сохранён. Можно повторить запрос или очистить историю: /clear.\n";
            })) return 1;
            continue;
        }
        request.push_back({llm_core::Role::Assistant, response.text});
        history = std::move(request);
        if (!writable(output) || !writable(errors)) return 1;
    }
}
} // namespace llm_console
