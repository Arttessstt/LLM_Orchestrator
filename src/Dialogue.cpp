#include "Dialogue.hpp"
#include "ToolLoop.hpp"
#include <functional>
#include <istream>
#include <ostream>
#include <string>
#include <string_view>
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

bool writable(std::ostream& stream) { return static_cast<bool>(stream); }
template<class Fn> bool write_safely(std::ostream& stream, Fn&& fn) {
    try { fn(); } catch (const std::ios_base::failure&) { return false; }
    return writable(stream);
}

void print_safe_profile_error(std::ostream& output, const llm_core::Error& error,
                              std::optional<std::string_view> profile_id = std::nullopt) {
    output << "Ошибка [" << llm_core::error_code_name(error.code) << "]";
    if (error.http_status) output << " (HTTP " << *error.http_status << ')';
    if (profile_id) output << ", профиль: " << *profile_id;
    output << '\n';
}

const ProfileDescriptor* profile_by_id(const ProfileCatalog& catalog, std::string_view id) {
    for (const auto& profile : catalog.profiles) if (profile.id == id) return &profile;
    return nullptr;
}

bool profile_command(const ProfileCatalog& catalog, std::string& selected_id,
                     llm_orchestrator::ProviderRouter& router, const EnvLookup& env_lookup,
                     std::vector<llm_core::Message>& history, std::string_view command,
                     std::ostream& output, std::ostream& errors) {
    const auto usage_error = [&](const char* message) {
        write_safely(errors, [&] { errors << "Ошибка [configuration]: " << message << '\n'; });
        return true;
    };
    if (command == "/models") {
        write_safely(output, [&] {
            for (const auto& profile : catalog.profiles) {
                output << profile.id << " | " << profile.model_name;
                if (profile.id == selected_id) output << " [выбран]";
                if (!profile.fallback.empty()) {
                    output << " | резерв: ";
                    for (std::size_t i = 0; i < profile.fallback.size(); ++i) {
                        if (i) output << ", ";
                        output << profile.fallback[i];
                    }
                }
                output << '\n';
            }
        });
        return true;
    }
    if (command.starts_with("/models ") || command.starts_with("/models\t"))
        return usage_error("Используйте /models без аргументов.");

    if (command == "/use" || command.starts_with("/use ") || command.starts_with("/use\t")) {
        const auto id = trim(std::string(command.substr(4)));
        if (id.empty() || id.find_first_of(" \t\r\n") != std::string::npos)
            return usage_error("Формат команды: /use <id>.");
        if (!profile_by_id(catalog, id)) return usage_error("Профиль не найден.");
        if (id == selected_id) {
            write_safely(output, [&] { output << "Выбранный профиль не изменился.\n"; });
            return true;
        }
        auto prepared = prepare_profile_chain(catalog, id, env_lookup);
        if (!prepared.ok()) {
            write_safely(errors, [&] { print_safe_profile_error(errors, *prepared.error); });
            return true;
        }
        if (const auto error = router.configure_chain(std::move(prepared.chain))) {
            write_safely(errors, [&] { print_safe_profile_error(errors, *error); });
            return true;
        }
        selected_id = id;
        history = {system_message};
        write_safely(output, [&] { output << "Выбран профиль: " << selected_id << ". История очищена.\n"; });
        return true;
    }
    return false;
}
} // namespace

void print_error(std::ostream& output, const llm_core::Error& error) {
    output << "Ошибка [" << llm_core::error_code_name(error.code) << "]";
    if (error.http_status) output << " (HTTP " << *error.http_status << ')';
    output << ": " << error.message << '\n';
}

namespace {
template<class Turn>
int run_dialogue_core(std::istream& input, std::ostream& output, std::ostream& errors,
                      bool tools_enabled, Turn&& turn,
                      const std::function<bool(std::vector<llm_core::Message>&, std::string_view)>& command_hook = {}) {
    std::vector<llm_core::Message> history{system_message};
    if (!write_safely(output, [&] { output << (tools_enabled
        ? "Введите сообщение. /clear — очистить историю, /exit — выйти. Очистка истории не отменяет действий инструментов.\n"
        : "Введите сообщение. /clear — очистить историю, /exit — выйти.\n"); }) || !writable(errors)) return 1;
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
        if (command_hook && command_hook(history, command)) {
            if (!writable(output) || !writable(errors)) return 1;
            continue;
        }
        if (!write_safely(errors, [&] { errors.flush(); })) return 1;
        turn(history, line);
        if (!writable(output) || !writable(errors)) return 1;
    }
}
} // namespace

int run_dialogue(llm_core::IProvider& provider, const llm_core::GenerationConfig& config,
                 std::istream& input, std::ostream& output, std::ostream& errors) {
    return run_dialogue_core(input, output, errors, false,
        [&](std::vector<llm_core::Message>& history, const std::string& line) {
            auto request = history;
            request.push_back({llm_core::Role::User, line});
            if (!write_safely(output, [&] { output << "Ассистент: " << std::flush; })) return;
            auto response = provider.stream(request, config, [&output](const std::string& chunk) {
                return write_safely(output, [&] { output << chunk << std::flush; });
            });
            if (response.ok() && response.assistant_message && !response.assistant_message->tool_calls.empty()) {
                response.error = llm_core::Error{llm_core::ErrorCode::InvalidResponse,
                    "Текстовый режим не исполняет вызовы инструментов.", std::nullopt};
                response.assistant_message.reset();
            }
            if (!write_safely(output, [&] { output << '\n'; })) return;
            if (!response.ok()) {
                write_safely(errors, [&] { print_error(errors, *response.error); errors << "Обмен не сохранён. Можно повторить запрос или очистить историю: /clear.\n"; });
                return;
            }
            request.push_back({llm_core::Role::Assistant, response.text});
            history = std::move(request);
        });
}

int run_tool_dialogue(llm_core::IProvider& provider, const llm_tools::ToolRegistry& registry,
                      const llm_orchestrator::ToolLoopOptions& options,
                      std::istream& input, std::ostream& output, std::ostream& errors) {
    return run_dialogue_core(input, output, errors, true,
        [&](std::vector<llm_core::Message>& history, const std::string& line) {
            const auto previous_size = history.size();
            auto result = llm_orchestrator::run_tool_turn(provider, registry, history, line, options);
            history = std::move(result.history);
            if (result.response.ok()) {
                write_safely(output, [&] { output << "Ассистент: " << result.response.text << '\n'; });
                return;
            }
            write_safely(errors, [&] { print_error(errors, *result.response.error); });
            if (history.size() > previous_size) {
                write_safely(errors, [&] { errors << "История вызовов и результатов сохранена. При повторе действия могут выполниться снова.\n"; });
            } else {
                write_safely(errors, [&] { errors << "Обмен не сохранён.\n"; });
            }
        });
}

int run_profile_dialogue(const ProfileCatalog& catalog, const llm_core::GenerationConfig& config,
                        std::istream& input, std::ostream& output, std::ostream& errors,
                        EnvLookup env_lookup) {
    llm_orchestrator::ProviderRouter router;
    auto prepared = prepare_profile_chain(catalog, catalog.primary, env_lookup);
    if (!prepared.ok()) {
        write_safely(errors, [&] { print_safe_profile_error(errors, *prepared.error); });
        return 1;
    }
    if (const auto error = router.configure_chain(std::move(prepared.chain))) {
        write_safely(errors, [&] { print_safe_profile_error(errors, *error); });
        return 1;
    }
    std::string selected_id = catalog.primary;
    const auto command_hook = [&](std::vector<llm_core::Message>& history, std::string_view command) {
        return profile_command(catalog, selected_id, router, env_lookup, history, command, output, errors);
    };

    return run_dialogue_core(input, output, errors, false,
        [&](std::vector<llm_core::Message>& history, const std::string& line) {
            auto request = history;
            request.push_back({llm_core::Role::User, line});
            if (!write_safely(output, [&] { output << "Ассистент: " << std::flush; })) return;
            auto response = router.stream(request, config, [&output](const std::string& chunk) {
                return write_safely(output, [&] { output << chunk << std::flush; });
            });
            if (response.ok() && response.assistant_message && !response.assistant_message->tool_calls.empty()) {
                response.error = llm_core::Error{llm_core::ErrorCode::InvalidResponse,
                    "Текстовый режим не исполняет вызовы инструментов.", std::nullopt};
                response.assistant_message.reset();
            }
            if (!write_safely(output, [&] { output << '\n'; })) return;
            if (!response.ok()) {
                const auto attempted = router.last_attempted_profile_id();
                write_safely(errors, [&] {
                    print_safe_profile_error(errors, *response.error,
                        attempted ? std::optional<std::string_view>{*attempted} : std::nullopt);
                    errors << "Обмен не сохранён. Можно повторить запрос или очистить историю: /clear.\n";
                });
                return;
            }
            request.push_back({llm_core::Role::Assistant, response.text});
            history = std::move(request);
            const auto answered = router.successful_profile_id();
            if (answered) write_safely(output, [&] { output << "Ответил профиль: " << *answered << '\n'; });
        }, command_hook);
}

int run_profile_tool_dialogue(const ProfileCatalog& catalog, const llm_tools::ToolRegistry& registry,
                              const llm_orchestrator::ToolLoopOptions& options,
                              std::istream& input, std::ostream& output, std::ostream& errors,
                              EnvLookup env_lookup) {
    llm_orchestrator::ProviderRouter router;
    auto prepared = prepare_profile_chain(catalog, catalog.primary, env_lookup);
    if (!prepared.ok()) {
        write_safely(errors, [&] { print_safe_profile_error(errors, *prepared.error); });
        return 1;
    }
    if (const auto error = router.configure_chain(std::move(prepared.chain))) {
        write_safely(errors, [&] { print_safe_profile_error(errors, *error); });
        return 1;
    }
    std::string selected_id = catalog.primary;
    const auto command_hook = [&](std::vector<llm_core::Message>& history, std::string_view command) {
        return profile_command(catalog, selected_id, router, env_lookup, history, command, output, errors);
    };

    return run_dialogue_core(input, output, errors, true,
        [&](std::vector<llm_core::Message>& history, const std::string& line) {
            const auto previous_size = history.size();
            const auto primary = router.primary_provider();
            if (!primary) {
                write_safely(errors, [&] { errors << "Ошибка [configuration], профиль: " << selected_id << '\n'; });
                return;
            }
            auto result = llm_orchestrator::run_tool_turn(*primary, registry, history, line, options);
            history = std::move(result.history);
            if (result.response.ok()) {
                write_safely(output, [&] {
                    output << "Ассистент: " << result.response.text << '\n'
                           << "Ответил профиль: " << selected_id << '\n';
                });
                return;
            }
            write_safely(errors, [&] {
                print_safe_profile_error(errors, *result.response.error, selected_id);
                if (history.size() > previous_size)
                    errors << "История вызовов и результатов сохранена. При повторе действия могут выполниться снова.\n";
                else
                    errors << "Обмен не сохранён.\n";
            });
        }, command_hook);
}
} // namespace llm_console
