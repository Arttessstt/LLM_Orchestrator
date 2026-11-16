#include "ToolLoop.hpp"

#include <iterator>
#include <set>
#include <functional>

namespace llm_orchestrator {
namespace {

using namespace llm_core;

Response failed(ErrorCode code, std::string message) {
    Response response;
    response.error = Error{code, std::move(message), std::nullopt};
    return response;
}

bool valid_history(const std::vector<Message>& history) {
    std::set<std::string> turn_ids;
    for (std::size_t i = 0; i < history.size(); ++i) {
        const auto& message = history[i];
        if (message.role == Role::System || message.role == Role::User) {
            if (message.role == Role::User) turn_ids.clear();
            if (!message.content || !message.tool_calls.empty() || message.tool_call_id) return false;
        } else if (message.role == Role::Assistant) {
            if (message.tool_call_id || (message.tool_calls.empty() && !message.content)) return false;
            for (const auto& call : message.tool_calls) {
                if (call.id.empty() || call.name.empty() || !turn_ids.insert(call.id).second) return false;
            }
            if (message.tool_calls.size() > history.size() - i - 1) return false;
            for (std::size_t j = 0; j < message.tool_calls.size(); ++j) {
                const auto& result = history[i + j + 1];
                if (result.role != Role::Tool || !result.content || !result.tool_calls.empty() ||
                    !result.tool_call_id || *result.tool_call_id != message.tool_calls[j].id) return false;
            }
            i += message.tool_calls.size();
        } else if (message.role == Role::Tool) {
            return false;
        } else {
            return false;
        }
    }
    return true;
}

bool valid_assistant(const Message& message, const std::set<std::string>& previous_ids) {
    if (message.role != Role::Assistant || message.tool_call_id ||
        (message.tool_calls.empty() && !message.content)) return false;
    std::set<std::string> batch_ids;
    for (const auto& call : message.tool_calls) {
        if (call.id.empty() || call.name.empty() || previous_ids.contains(call.id) ||
            !batch_ids.insert(call.id).second) return false;
    }
    return true;
}

std::string not_executed_content() {
    return R"({"ok":false,"error":{"code":"not_executed","message":"Tool call was not executed."}})";
}

Message tool_result(const ToolCall& call, std::string content) {
    return {Role::Tool, std::move(content), {}, call.id};
}

} // namespace

namespace {
ToolLoopResult run_tool_turn_impl(IProvider& provider, const llm_tools::ToolRegistry& registry,
                                  const std::vector<Message>& history, std::string user_text,
                                  ToolLoopOptions options,
                                  const std::function<Response(const std::vector<Message>&, const GenerationConfig&)>& request,
                                  const StopCallback& should_stop) {
    ToolLoopResult result;
    result.history = history;
    if (options.max_model_requests <= 0 || !valid_history(history)) {
        result.response = failed(ErrorCode::InvalidConfiguration,
            options.max_model_requests <= 0 ? "Лимит обращений к модели должен быть положительным."
                                            : "История содержит незавершённую или некорректную пачку инструментов.");
        return result;
    }

    const auto definitions = registry.definitions();
    if (!options.generation.tools.is_array() ||
        (!options.generation.tools.empty() && options.generation.tools != definitions)) {
        result.response = failed(ErrorCode::InvalidConfiguration,
                                 "Определения инструментов должны совпадать с реестром.");
        return result;
    }
    options.generation.tools = definitions;

    auto working = history;
    working.push_back({Role::User, std::move(user_text)});
    std::set<std::string> turn_ids;
    const auto limit = static_cast<std::size_t>(options.max_model_requests);
    bool has_closed_batch = false;

    const auto fail_turn = [&](Response response) {
        response.assistant_message.reset();
        result.response = std::move(response);
        if (has_closed_batch) result.history = std::move(working);
        return result;
    };
    const auto cancelled = [](Response response = {}) {
        response.assistant_message.reset();
        response.error = Error{ErrorCode::Cancelled, "Ход отменён.", std::nullopt};
        return response;
    };
    Response last_response;

    while (result.model_requests < limit) {
        if (should_stop && should_stop()) return fail_turn(cancelled(std::move(last_response)));
        ++result.model_requests;
        auto response = request(working, options.generation);
        if (!response.ok()) return fail_turn(std::move(response));
        if (!response.assistant_message || !valid_assistant(*response.assistant_message, turn_ids)) {
            response.error = Error{ErrorCode::InvalidResponse,
                "Провайдер вернул некорректное сообщение assistant.", std::nullopt};
            return fail_turn(std::move(response));
        }

        response.text = response.assistant_message->content.value_or("");
        last_response = response;
        auto assistant = *response.assistant_message;
        if (assistant.tool_calls.empty()) {
            working.push_back(std::move(assistant));
            result.response = std::move(response);
            result.history = std::move(working);
            return result;
        }

        for (const auto& call : assistant.tool_calls) turn_ids.insert(call.id);
        std::vector<Message> batch;
        batch.reserve(assistant.tool_calls.size() + 1);
        batch.push_back(assistant);
        if (should_stop && should_stop()) {
            for (const auto& call : assistant.tool_calls) batch.push_back(tool_result(call, not_executed_content()));
            working.insert(working.end(), std::make_move_iterator(batch.begin()),
                           std::make_move_iterator(batch.end()));
            has_closed_batch = true;
            return fail_turn(cancelled(response));
        }
        if (result.model_requests == limit) {
            for (const auto& call : assistant.tool_calls) batch.push_back(tool_result(call, not_executed_content()));
            working.insert(working.end(), std::make_move_iterator(batch.begin()),
                           std::make_move_iterator(batch.end()));
            has_closed_batch = true;
            response.error = Error{ErrorCode::ToolRoundLimit,
                "Достигнут предел обращений к модели.", std::nullopt};
            return fail_turn(std::move(response));
        }

        bool execution_failed = false;
        for (std::size_t i = 0; i < assistant.tool_calls.size(); ++i) {
            const auto& call = assistant.tool_calls[i];
            if (should_stop && should_stop()) {
                for (; i < assistant.tool_calls.size(); ++i)
                    batch.push_back(tool_result(assistant.tool_calls[i], not_executed_content()));
                working.insert(working.end(), std::make_move_iterator(batch.begin()),
                               std::make_move_iterator(batch.end()));
                has_closed_batch = true;
                return fail_turn(cancelled(response));
            }
            if (execution_failed) {
                batch.push_back(tool_result(call, not_executed_content()));
                continue;
            }
            auto invoked = registry.invoke_for_model(call.name, call.arguments_json);
            execution_failed = invoked.execution_failed;
            batch.push_back(tool_result(call, std::move(invoked.content)));
        }
        working.insert(working.end(), std::make_move_iterator(batch.begin()),
                       std::make_move_iterator(batch.end()));
        has_closed_batch = true;
    }

    return fail_turn(failed(ErrorCode::ToolRoundLimit, "Достигнут предел обращений к модели."));
}
} // namespace

ToolLoopResult run_tool_turn(IProvider& provider, const llm_tools::ToolRegistry& registry,
                             const std::vector<Message>& history, std::string user_text,
                             ToolLoopOptions options) {
    return run_tool_turn_impl(provider, registry, history, std::move(user_text), std::move(options),
        [&provider](const auto& prompt, const auto& config) { return provider.generate(prompt, config); }, {});
}

ToolLoopResult run_tool_turn_stream(IProvider& provider, const llm_tools::ToolRegistry& registry,
                                    const std::vector<Message>& history, std::string user_text,
                                    StreamCallback on_text, ToolLoopOptions options, StopCallback should_stop) {
    return run_tool_turn_impl(provider, registry, history, std::move(user_text), std::move(options),
        [&provider, &on_text, &should_stop](const auto& prompt, const auto& config) {
            return provider.stream(prompt, config, on_text, should_stop);
        }, should_stop);
}

} // namespace llm_orchestrator
