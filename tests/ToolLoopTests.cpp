#include "ToolLoop.hpp"

#include <iostream>
#include <limits>
#include <stdexcept>

namespace {
using namespace llm_core;
using Json = llm_tools::Json;

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

struct Arguments { int value{}; };

struct ScriptedProvider : IProvider {
    std::vector<Response> responses;
    std::vector<std::vector<Message>> prompts;
    std::vector<GenerationConfig> configs;

    Response generate(const std::vector<Message>& prompt, const GenerationConfig& config) override {
        prompts.push_back(prompt);
        configs.push_back(config);
        if (responses.empty()) throw std::runtime_error("Unexpected model request");
        auto response = std::move(responses.front());
        responses.erase(responses.begin());
        return response;
    }
    Response stream(const std::vector<Message>& prompt, const GenerationConfig& config,
                    StreamCallback callback, StopCallback = {}) override {
        prompts.push_back(prompt);
        configs.push_back(config);
        if (responses.empty()) throw std::runtime_error("Unexpected stream request");
        auto response = std::move(responses.front());
        responses.erase(responses.begin());
        if (response.ok() && response.assistant_message && response.assistant_message->content && callback &&
            !response.assistant_message->content->empty() && !callback(*response.assistant_message->content)) {
            response.text = *response.assistant_message->content;
            response.assistant_message.reset();
            response.error = Error{ErrorCode::Cancelled, "cancelled", std::nullopt};
        }
        return response;
    }
    std::string get_provider_name() const override { return "scripted"; }

    static Response failure(ErrorCode code, std::string message, std::string text = {}) {
        Response response;
        response.text = std::move(text);
        response.error = Error{code, std::move(message), std::nullopt};
        return response;
    }
};

Response assistant(std::optional<std::string> content, std::vector<ToolCall> calls = {},
                   std::string model = "model", int prompt_tokens = 1, int completion_tokens = 2) {
    Response response;
    response.text = content.value_or("");
    response.model_name = std::move(model);
    response.prompt_tokens = prompt_tokens;
    response.completion_tokens = completion_tokens;
    response.assistant_message = Message{Role::Assistant, std::move(content), std::move(calls), std::nullopt};
    return response;
}

Message tool_call(std::string id, std::string name, std::string arguments) {
    return Message{Role::Assistant, std::nullopt,
                   {{std::move(id), std::move(name), std::move(arguments)}}, std::nullopt};
}

std::string code(const Message& message) {
    require(message.role == Role::Tool && message.content, "Expected a tool result");
    return Json::parse(*message.content).at("error").at("code").get<std::string>();
}

llm_tools::ToolRegistry make_registry(int& calls, std::vector<int>* order = nullptr) {
    llm_tools::ToolRegistry registry;
    registry.register_tool<Arguments>("add", "Add one", [&calls, order](Arguments& args) {
        ++calls;
        if (order) order->push_back(args.value);
        return args.value + 1;
    }, llm_tools::field("value", "Value", &Arguments::value));
    return registry;
}

std::vector<Message> initial_history() {
    return {{Role::System, "system"}};
}

bool same_history(const std::vector<Message>& left, const std::vector<Message>& right) {
    if (left.size() != right.size()) return false;
    for (std::size_t i = 0; i < left.size(); ++i) {
        if (left[i].role != right[i].role || left[i].content != right[i].content ||
            left[i].tool_call_id != right[i].tool_call_id || left[i].tool_calls.size() != right[i].tool_calls.size()) {
            return false;
        }
        for (std::size_t j = 0; j < left[i].tool_calls.size(); ++j) {
            const auto& a = left[i].tool_calls[j];
            const auto& b = right[i].tool_calls[j];
            if (a.id != b.id || a.name != b.name || a.arguments_json != b.arguments_json) return false;
        }
    }
    return true;
}

void sequential_loop_and_metadata() {
    int calls = 0;
    std::vector<int> order;
    auto registry = make_registry(calls, &order);
    ScriptedProvider provider;
    provider.responses = {
        assistant("Working", {{"id-1", "add", R"({"value":1})"},
                               {"id-2", "add", R"({"value":2})"}}, "first", 10, 20),
        assistant("Done", {}, "last", 30, 40)};
    GenerationConfig generation;
    const auto result = llm_orchestrator::run_tool_turn(provider, registry, initial_history(), "question",
        {.generation = generation});

    require(result.response.ok() && result.response.text == "Done" && result.response.model_name == "last" &&
            result.response.prompt_tokens == 30 && result.response.completion_tokens == 40,
            "Final response or last-request metadata was not preserved");
    require(result.model_requests == 2 && calls == 2 && order == std::vector<int>({1, 2}),
            "Tool calls were not sequential or request count is wrong");
    require(generation.tools.empty() && provider.configs[0].tools == registry.definitions(),
            "Registry definitions were not copied into the local generation config");
    require(result.history.size() == 6 && result.history[2].role == Role::Assistant &&
            result.history[2].content == "Working" && result.history[3].tool_call_id == "id-1" &&
            result.history[4].tool_call_id == "id-2" && result.history.back().content == "Done",
            "Closed batch or assistant text was lost from history");
    require(Json::parse(*result.history[3].content).at("result") == 2 &&
            Json::parse(*result.history[4].content).at("result") == 3,
            "Tool result envelopes are wrong");
}

void recoverable_errors_continue() {
    int calls = 0;
    auto registry = make_registry(calls);
    ScriptedProvider provider;
    provider.responses = {
        assistant(std::nullopt, {{"u", "missing", "{"}, {"j", "add", "{"},
                                 {"a", "add", R"({"value":"wrong"})"}}),
        assistant("Recovered")};
    const auto result = llm_orchestrator::run_tool_turn(provider, registry, initial_history(), "q");
    require(result.response.ok() && result.model_requests == 2 && calls == 0,
            "Recoverable argument errors stopped the loop or invoked an invalid tool");
    require(code(result.history[3]) == "unknown_tool" && code(result.history[4]) == "invalid_json" &&
            code(result.history[5]) == "invalid_arguments",
            "Recoverable tool error categories or order are wrong");
}

void execution_failure_stops_batch_and_keeps_history() {
    int calls = 0;
    int later = 0;
    auto registry = make_registry(calls);
    registry.register_tool<Arguments>("explode", "Throws after a side effect", [&calls](Arguments&) -> int {
        ++calls;
        throw std::invalid_argument("private callable error");
    }, llm_tools::field("value", "Value", &Arguments::value));
    registry.register_tool<Arguments>("later", "Must not run", [&later](Arguments&) {
        ++later;
    }, llm_tools::field("value", "Value", &Arguments::value));
    ScriptedProvider provider;
    provider.responses = {
        assistant("Partial", {{"e", "explode", R"({"value":1})"}, {"l", "later", R"({"value":1})"}}),
        assistant("Reported")};
    const auto result = llm_orchestrator::run_tool_turn(provider, registry, initial_history(), "q");
    require(result.response.ok() && result.history.size() == 6 && calls == 1 && later == 0,
            "Execution failure did not stop the batch and continue the model loop");
    require(code(result.history[3]) == "execution_error" && code(result.history[4]) == "not_executed" &&
            result.history[3].content->find("private callable error") == std::string::npos,
            "Execution failure envelope is unsafe or remaining ID was not closed");
}

void nested_argument_error_is_execution_failure() {
    llm_tools::ToolRegistry registry;
    int outer_calls = 0;
    int later_calls = 0;
    registry.register_tool<Arguments>("inner", "Requires a value", [](Arguments& args) {
        return args.value;
    }, llm_tools::field("value", "Value", &Arguments::value));
    registry.register_tool<Arguments>("outer", "Calls an invalid nested tool", [&registry, &outer_calls](Arguments&) {
        ++outer_calls;
        static_cast<void>(registry.invoke("inner", Json::object()));
        return 1;
    }, llm_tools::field("value", "Value", &Arguments::value));
    registry.register_tool<Arguments>("later", "Must not run", [&later_calls](Arguments&) {
        ++later_calls;
    }, llm_tools::field("value", "Value", &Arguments::value));
    ScriptedProvider provider;
    provider.responses = {assistant("Partial", {{"outer-id", "outer", R"({"value":1})"},
                                                   {"later-id", "later", R"({"value":1})"}}),
                          assistant("Done")};

    const auto result = llm_orchestrator::run_tool_turn(provider, registry, initial_history(), "q");
    require(result.response.ok() && outer_calls == 1 && later_calls == 0 &&
            code(result.history[3]) == "execution_error" && code(result.history[4]) == "not_executed" &&
            result.history[3].content->find("Missing required field") == std::string::npos,
            "Nested parse marker escaped a callable as a recoverable argument error");
}

void serialization_failure_stops_batch() {
    int later = 0;
    llm_tools::ToolRegistry registry;
    registry.register_tool<Arguments>("bad_utf8", "Invalid UTF-8 result", [](Arguments&) {
        return std::string(1, static_cast<char>(0xff));
    }, llm_tools::field("value", "Value", &Arguments::value));
    registry.register_tool<Arguments>("later", "Must not run", [&later](Arguments&) {
        ++later;
    }, llm_tools::field("value", "Value", &Arguments::value));
    ScriptedProvider provider;
    provider.responses = {assistant("Partial", {{"x", "bad_utf8", R"({"value":1})"}, {"y", "later", R"({"value":1})"}}),
                          assistant("Done")};
    const auto result = llm_orchestrator::run_tool_turn(provider, registry, initial_history(), "q");
    require(result.response.ok() && later == 0 && code(result.history[3]) == "execution_error" &&
            code(result.history[4]) == "not_executed",
            "Envelope serialization failure did not stop remaining calls safely");

    llm_tools::ToolRegistry nonfinite_registry;
    int nonfinite_calls = 0;
    nonfinite_registry.register_tool<Arguments>("nonfinite", "Non-finite result", [&nonfinite_calls](Arguments&) {
        ++nonfinite_calls;
        return std::numeric_limits<double>::infinity();
    }, llm_tools::field("value", "Value", &Arguments::value));
    nonfinite_registry.register_tool<Arguments>("later", "Must not run", [&later](Arguments&) {
        ++later;
    }, llm_tools::field("value", "Value", &Arguments::value));
    ScriptedProvider nonfinite_provider;
    nonfinite_provider.responses = {assistant("Partial", {{"x", "nonfinite", R"({"value":1})"},
                                                           {"y", "later", R"({"value":1})"}}),
                                    assistant("Done")};
    const auto nonfinite_result = llm_orchestrator::run_tool_turn(nonfinite_provider, nonfinite_registry,
                                                                   initial_history(), "q");
    require(nonfinite_calls == 1 && later == 0 && code(nonfinite_result.history[3]) == "execution_error" &&
            code(nonfinite_result.history[4]) == "not_executed",
            "Non-finite serialization failure did not close the batch safely");
}

void preflight_and_limit_are_atomic() {
    int calls = 0;
    auto registry = make_registry(calls);
    {
        ScriptedProvider provider;
        provider.responses = {assistant("Partial", {{"ok", "add", R"({"value":1})"},
                                                   {"", "add", R"({"value":2})"}})};
        const auto result = llm_orchestrator::run_tool_turn(provider, registry, initial_history(), "q");
        require(result.response.error && result.response.error->code == ErrorCode::InvalidResponse &&
                calls == 0 && same_history(result.history, initial_history()) && result.model_requests == 1,
                "Malformed later ID allowed an earlier side effect");
    }
    {
        ScriptedProvider provider;
        provider.responses = {assistant("Not executed", {{"last", "add", R"({"value":1})"}}, "m", 8, 9)};
        llm_orchestrator::ToolLoopOptions options;
        options.max_model_requests = 1;
        const auto result = llm_orchestrator::run_tool_turn(provider, registry, initial_history(), "q", options);
        require(result.response.error && result.response.error->code == ErrorCode::ToolRoundLimit &&
                result.response.model_name == "m" && result.response.prompt_tokens == 8 && calls == 0 &&
                result.model_requests == 1 && result.history.size() == 4 &&
                code(result.history.back()) == "not_executed",
                "Calls on the last permitted request were executed or not retained");
    }
    {
        ScriptedProvider provider;
        llm_orchestrator::ToolLoopOptions options;
        options.max_model_requests = 0;
        const auto result = llm_orchestrator::run_tool_turn(provider, registry, initial_history(), "q", options);
        require(result.response.error && result.response.error->code == ErrorCode::InvalidConfiguration &&
                provider.prompts.empty() && result.model_requests == 0,
                "Invalid request limit reached the provider");
    }
    {
        ScriptedProvider provider;
        GenerationConfig generation;
        generation.tools = Json::array({Json{{"type", "function"}}});
        llm_orchestrator::ToolLoopOptions options{generation, 2};
        const auto result = llm_orchestrator::run_tool_turn(provider, registry, initial_history(), "q", options);
        require(result.response.error && result.response.error->code == ErrorCode::InvalidConfiguration &&
                provider.prompts.empty(), "Mismatched definitions reached the provider");
    }
}

void failures_preserve_only_closed_history() {
    int calls = 0;
    auto registry = make_registry(calls);
    const auto history = initial_history();
    {
        ScriptedProvider provider;
        provider.responses = {ScriptedProvider::failure(ErrorCode::Network, "offline", "partial")};
        const auto result = llm_orchestrator::run_tool_turn(provider, registry, history, "q");
        require(result.response.error && result.response.text == "partial" &&
                !result.response.assistant_message && same_history(result.history, history) && result.model_requests == 1,
                "Failure before a closed batch did not roll back the new exchange");
    }
    {
        ScriptedProvider provider;
        provider.responses = {
            assistant(std::nullopt, {{"invalid", "missing", "{"}}),
            ScriptedProvider::failure(ErrorCode::Network, "offline", "partial")};
        const auto result = llm_orchestrator::run_tool_turn(provider, registry, history, "q");
        require(result.response.error && result.response.text == "partial" &&
                !result.response.assistant_message && result.history.size() == 4 &&
                code(result.history.back()) == "unknown_tool" && result.model_requests == 2,
                "Network failure discarded a closed validation-only batch or partial text state");
    }
    {
        ScriptedProvider provider;
        provider.responses = {
            assistant(std::nullopt, {{"done", "add", R"({"value":4})"}}),
            ScriptedProvider::failure(ErrorCode::Network, "offline")};
        const auto before = calls;
        const auto result = llm_orchestrator::run_tool_turn(provider, registry, history, "q");
        require(result.response.error && result.history.size() == 4 && calls == before + 1 &&
                result.history[2].tool_calls.size() == 1 &&
                Json::parse(*result.history[3].content).at("ok") == true &&
                result.model_requests == 2,
                "Network failure discarded an executed closed batch");
    }
}

void input_history_and_turn_ids() {
    int calls = 0;
    auto registry = make_registry(calls);
    {
        ScriptedProvider provider;
        const std::vector<Message> invalid{{Role::Assistant, std::nullopt,
            {{"open", "add", "{}"}}, std::nullopt}};
        const auto result = llm_orchestrator::run_tool_turn(provider, registry, invalid, "q");
        require(result.response.error && result.response.error->code == ErrorCode::InvalidConfiguration &&
                same_history(result.history, invalid) && provider.prompts.empty() && result.model_requests == 0,
                "Unclosed input history reached the provider");
    }
    {
        ScriptedProvider provider;
        provider.responses = {assistant(std::nullopt, {{"same", "add", R"({"value":1})"}}),
                              assistant(std::nullopt, {{"same", "add", R"({"value":2})"}})};
        const std::vector<Message> previous_turn{
            {Role::User, "old"},
            {Role::Assistant, std::nullopt, {{"same", "add", R"({"value":1})"}}, std::nullopt},
            {Role::Tool, R"({"ok":true,"result":2})", {}, "same"}};
        const auto result = llm_orchestrator::run_tool_turn(provider, registry, previous_turn, "new");
        require(result.response.error && result.response.error->code == ErrorCode::InvalidResponse &&
                calls == 1 && result.history.size() == 6 && result.history[4].role == Role::Assistant &&
                result.history[5].tool_call_id == "same" && result.model_requests == 2,
                "Duplicate ID within the new user turn allowed a second side effect");
    }
    {
        ScriptedProvider prior_provider;
        const auto before = calls;
        prior_provider.responses = {assistant(std::nullopt, {{"same", "add", R"({"value":1})"}}),
                                    assistant("Old final")};
        const auto previous = llm_orchestrator::run_tool_turn(prior_provider, registry, initial_history(), "old");
        ScriptedProvider next_provider;
        next_provider.responses = {assistant(std::nullopt, {{"same", "add", R"({"value":2})"}}),
                                   assistant("Done")};
        const auto result = llm_orchestrator::run_tool_turn(next_provider, registry, previous.history, "new");
        require(previous.response.ok() && result.response.ok() && calls == before + 2 && result.model_requests == 2,
                "ID reuse in a new user turn was rejected");
    }
    {
        ScriptedProvider provider;
        provider.responses = {Response{}}; // A text-only legacy provider cannot supply the agreed full message.
        const auto result = llm_orchestrator::run_tool_turn(provider, registry, initial_history(), "q");
        require(result.response.error && result.response.error->code == ErrorCode::InvalidResponse &&
                !result.response.assistant_message && same_history(result.history, initial_history()),
                "Missing full assistant message was silently accepted");
    }
}

void streaming_loop_cancellation_and_shared_history() {
    int calls = 0;
    auto registry = make_registry(calls);
    {
        ScriptedProvider provider;
        provider.responses = {assistant("partial", {{"one", "add", R"({"value":1})"},
                                                      {"two", "add", R"({"value":2})"}}, "stream-model", 11, 12)};
        int polls = 0;
        const auto result = llm_orchestrator::run_tool_turn_stream(provider, registry, initial_history(), "q",
            [](const std::string&) { return true; }, {}, [&polls] { return ++polls == 4; });
        require(result.response.error && result.response.error->code == ErrorCode::Cancelled &&
                result.history.size() == 5 && result.history[2].tool_calls.size() == 2 &&
                Json::parse(*result.history[3].content).at("ok") == true &&
                code(result.history[4]) == "not_executed" && calls == 1 && result.response.text == "partial" &&
                result.response.model_name == "stream-model" && result.response.prompt_tokens == 11,
                "Streaming cancellation did not close a partially executed accepted batch");
    }
    {
        ScriptedProvider provider;
        provider.responses = {assistant("partial", {{"unaccepted", "add", R"({"value":1})"}})};
        const auto result = llm_orchestrator::run_tool_turn_stream(provider, registry, initial_history(), "q",
            [](const std::string&) { return false; });
        require(result.response.error && result.response.error->code == ErrorCode::Cancelled &&
                !result.response.assistant_message && same_history(result.history, initial_history()),
                "Callback cancellation accepted an unfinished streamed batch");
    }
    {
        ScriptedProvider provider;
        int polls = 0;
        const auto result = llm_orchestrator::run_tool_turn_stream(provider, registry, initial_history(), "q",
            [](const std::string&) { return true; }, {}, [&polls] { return ++polls == 1; });
        require(result.response.error && result.response.error->code == ErrorCode::Cancelled &&
                provider.prompts.empty() && same_history(result.history, initial_history()),
                "Pre-cancelled streaming turn reached the provider");
    }
    {
        ScriptedProvider provider;
        provider.responses = {assistant("progress", {{"first", "add", R"({"value":1})"}}), assistant("done")};
        std::string shown;
        const auto result = llm_orchestrator::run_tool_turn_stream(provider, registry, initial_history(), "q",
            [&shown](const std::string& chunk) { shown += chunk; return true; });
        require(result.response.ok() && shown == "progressdone" && provider.prompts.size() == 2 &&
                provider.prompts[1].size() == 4 && provider.prompts[1][2].tool_calls.size() == 1 &&
                provider.prompts[1][3].tool_call_id == "first",
                "Streaming model request did not preserve the closed assistant/tool history");
    }
    {
        ScriptedProvider provider;
        provider.responses = {assistant("partial", {{"closed", "add", R"({"value":3})"}}, "last-model", 13, 14)};
        provider.responses[0].text.clear();
        int polls = 0;
        const auto result = llm_orchestrator::run_tool_turn_stream(provider, registry, initial_history(), "q",
            [](const std::string&) { return true; }, {}, [&polls] { return ++polls == 4; });
        require(result.response.error && result.response.error->code == ErrorCode::Cancelled &&
                result.response.text == "partial" && result.response.model_name == "last-model" &&
                result.response.prompt_tokens == 13 && result.history.size() == 4 && provider.prompts.size() == 1 &&
                Json::parse(*result.history.back().content).at("ok") == true,
                "Cancellation before the next request lost last response metadata or closed history");
    }
}

} // namespace

int main() {
    try {
        sequential_loop_and_metadata();
        recoverable_errors_continue();
        execution_failure_stops_batch_and_keeps_history();
        nested_argument_error_is_execution_failure();
        serialization_failure_stops_batch();
        preflight_and_limit_are_atomic();
        failures_preserve_only_closed_history();
        input_history_and_turn_ids();
        streaming_loop_cancellation_and_shared_history();
        std::cout << "tool loop tests passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
