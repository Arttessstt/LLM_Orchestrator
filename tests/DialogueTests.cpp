#include "Dialogue.hpp"
#include "httplib.h"
#include "json.hpp"
#include <algorithm>
#include <iostream>
#include <mutex>
#include <streambuf>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <utility>

namespace {
void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

class LocalApi final {
public:
    LocalApi(int status = 200, std::string body =
        R"({"choices":[{"message":{"role":"assistant","content":"mock answer"}}],"model":"mock"})")
        : status_(status), body_(std::move(body)) {
        server_.Post(".*", [this](const httplib::Request& request, httplib::Response& response) {
            {
                std::lock_guard lock(mutex_);
                requests_.push_back(request.body);
            }
            response.status = status_;
            const bool streaming = request.body.find("\"stream\":true") != std::string::npos;
            if (status_ == 200 && streaming) {
                response.set_content("data: {\"choices\":[{\"delta\":{\"content\":\"mock answer\"},\"finish_reason\":\"stop\"}]}\n\n"
                                     "data: [DONE]\n\n", "text/event-stream");
            } else {
                response.set_content(body_, "application/json");
            }
        });
        port_ = server_.bind_to_any_port("127.0.0.1");
        require(port_ > 0, "Cannot bind local profile API");
        worker_ = std::thread([this] { server_.listen_after_bind(); });
        server_.wait_until_ready();
        if (!server_.is_running()) {
            server_.stop();
            worker_.join();
            throw std::runtime_error("Cannot start local profile API");
        }
    }
    ~LocalApi() { server_.stop(); if (worker_.joinable()) worker_.join(); }
    std::string url() const { return "http://127.0.0.1:" + std::to_string(port_) + "/v1"; }
    std::vector<std::string> requests() const {
        std::lock_guard lock(mutex_);
        return requests_;
    }
private:
    httplib::Server server_;
    std::thread worker_;
    int status_;
    std::string body_;
    int port_ = 0;
    mutable std::mutex mutex_;
    std::vector<std::string> requests_;
};

std::string profile_json(const std::string& id, const std::string& url,
                         const std::string& fallback = "[]",
                         const std::string& key_env = {}) {
    std::string value = "{\"id\":\"" + id + "\",\"base_url\":\"" + url +
                        "\",\"model_name\":\"mock-model\",\"fallback\":" + fallback;
    if (!key_env.empty()) value += ",\"api_key_env\":\"" + key_env + "\"";
    return value + "}";
}

llm_console::ProfileCatalog load_profiles(std::string text) {
    std::istringstream input(std::move(text));
    const auto loaded = llm_console::load_profile_catalog(input);
    require(loaded.ok(), "Test profile catalog did not load");
    return loaded.catalog;
}

std::string profile_document(const std::string& primary, const std::vector<std::string>& profiles) {
    std::string text = "{\"primary\":\"" + primary + "\",\"profiles\":[";
    for (std::size_t i = 0; i < profiles.size(); ++i) {
        if (i) text += ',';
        text += profiles[i];
    }
    return text + "]}";
}
class RecordingProvider final : public llm_core::IProvider {
public:
    std::vector<std::vector<llm_core::Message>> requests;
    std::vector<llm_core::GenerationConfig> configs;
    std::vector<llm_core::Response> responses;
    llm_core::Response generate(const std::vector<llm_core::Message>& prompt,
                                const llm_core::GenerationConfig& config) override {
        requests.push_back(prompt);
        configs.push_back(config);
        if (requests.size() > responses.size()) throw std::runtime_error("Unexpected request");
        return responses[requests.size() - 1];
    }
    llm_core::Response stream(const std::vector<llm_core::Message>& prompt,
                              const llm_core::GenerationConfig& config,
                              llm_core::StreamCallback callback,
                              llm_core::StopCallback = {}) override {
        auto response = generate(prompt, config);
        if (!response.text.empty() && !callback(response.text)) {
            response.error = llm_core::Error{llm_core::ErrorCode::Cancelled, "cancelled", std::nullopt};
        }
        return response;
    }
    std::string get_provider_name() const override { return "RecordingProvider"; }
};

class TextStreamProvider final : public llm_core::IProvider {
public:
    std::vector<std::vector<llm_core::Message>> requests;
    std::vector<llm_core::Response> responses;
    int stream_calls = 0;
    int generate_calls = 0;

    llm_core::Response generate(const std::vector<llm_core::Message>&,
                                const llm_core::GenerationConfig&) override {
        ++generate_calls;
        throw std::runtime_error("Text dialogue must use stream");
    }
    llm_core::Response stream(const std::vector<llm_core::Message>& prompt,
                              const llm_core::GenerationConfig&,
                              llm_core::StreamCallback callback,
                              llm_core::StopCallback = {}) override {
        ++stream_calls;
        requests.push_back(prompt);
        if (static_cast<std::size_t>(stream_calls) > responses.size()) throw std::runtime_error("Unexpected stream");
        auto response = responses[stream_calls - 1];
        if (!response.text.empty() && callback && !callback(response.text)) {
            response.error = llm_core::Error{llm_core::ErrorCode::Cancelled, "cancelled", std::nullopt};
            response.assistant_message.reset();
        }
        return response;
    }
    std::string get_provider_name() const override { return "TextStreamProvider"; }
};

struct CounterArgs { int amount = 0; };
class ToolProvider final : public llm_core::IProvider {
public:
    std::vector<std::vector<llm_core::Message>> requests;
    std::vector<llm_core::Response> responses;
    int generates = 0;
    int streams = 0;
    llm_core::Response generate(const std::vector<llm_core::Message>& prompt,
                                const llm_core::GenerationConfig&) override {
        requests.push_back(prompt);
        if (static_cast<std::size_t>(generates) >= responses.size()) throw std::runtime_error("Unexpected generate");
        return responses[generates++];
    }
    llm_core::Response stream(const std::vector<llm_core::Message>&,
                              const llm_core::GenerationConfig&,
                              llm_core::StreamCallback,
                              llm_core::StopCallback = {}) override {
        ++streams;
        throw std::runtime_error("Tool dialogue must not stream");
    }
    std::string get_provider_name() const override { return "ToolProvider"; }
};

class LimitedBuffer final : public std::streambuf {
public:
    explicit LimitedBuffer(std::size_t limit) : limit_(limit) {}
    std::string data;
protected:
    int_type overflow(int_type ch) override {
        if (traits_type::eq_int_type(ch, traits_type::eof())) return traits_type::not_eof(ch);
        if (data.size() >= limit_) return traits_type::eof();
        data.push_back(traits_type::to_char_type(ch));
        return ch;
    }
    std::streamsize xsputn(const char* source, std::streamsize count) override {
        const auto available = limit_ > data.size() ? limit_ - data.size() : 0;
        const auto written = (std::min)(static_cast<std::size_t>(count), available);
        data.append(source, written);
        return static_cast<std::streamsize>(written);
    }
private:
    std::size_t limit_;
};

class FailOnSecondSyncBuffer final : public std::stringbuf {
public:
    int sync() override { return ++syncs == 2 ? -1 : std::stringbuf::sync(); }
    int syncs = 0;
};

void expect_message(const std::vector<llm_core::Message>& messages, std::size_t index,
                    llm_core::Role role, const std::string& text);

llm_core::Response tool_answer(std::string text, std::vector<llm_core::ToolCall> calls = {}) {
    llm_core::Response response;
    response.assistant_message = llm_core::Message{llm_core::Role::Assistant,
        std::optional<std::string>{text},
        std::move(calls), std::nullopt};
    response.text = std::move(text);
    return response;
}

void tool_dialogue() {
    using llm_core::Role;
    llm_tools::ToolRegistry registry;
    int counter = 0;
    registry.register_tool<CounterArgs>("increment", "Increment counter",
        [&counter](CounterArgs& args) { counter += args.amount; return counter; },
        llm_tools::field("amount", "Increment", &CounterArgs::amount));
    ToolProvider provider;
    provider.responses = {
        tool_answer("progress is hidden", {{"id-1", "increment", R"({"amount":2})"}}),
        tool_answer("final answer"),
        tool_answer("progress is hidden", {{"id-2", "increment", R"({"amount":3})"}}),
        [] { auto r = tool_answer(""); r.error = llm_core::Error{llm_core::ErrorCode::Http, "network failed", 503}; return r; }(),
        tool_answer("after network failure")
    };
    std::istringstream input("first\nsecond\nthird\n/exit\nfourth\n");
    std::ostringstream output, errors;
    require(llm_console::run_tool_dialogue(provider, registry, {}, input, output, errors) == 0,
            "Tool dialogue failed");
    require(counter == 5 && provider.streams == 0 && provider.generates == 5,
            "Tool execution or provider method mismatch");
    require(provider.requests.size() == 5, "Unexpected tool model request count");
    require(provider.requests[2].size() == 6, "Successful tool turn was not saved once");
    expect_message(provider.requests[2], 1, Role::User, "first");
    require(provider.requests[2][2].role == Role::Assistant &&
            provider.requests[2][2].tool_calls.size() == 1, "Successful assistant tool call missing from history");
    require(provider.requests[2][3].role == Role::Tool &&
            provider.requests[2][3].tool_call_id == "id-1", "Tool result missing from next request");
    expect_message(provider.requests[2], 4, Role::Assistant, "final answer");
    expect_message(provider.requests[2], 5, Role::User, "second");
    require(provider.requests[3].back().role == Role::Tool, "Closed tool result missing after network failure");
    require(provider.requests[4].size() == 9, "Closed tool history was not adopted for the following user turn");
    require(provider.requests[4][6].role == Role::Assistant &&
            provider.requests[4][7].role == Role::Tool &&
            provider.requests[4][7].tool_call_id == "id-2", "Failed turn closed batch missing in following turn");
    expect_message(provider.requests[4], 8, Role::User, "third");
    require(output.str().find("final answer") != std::string::npos &&
            output.str().find("progress is hidden") == std::string::npos &&
            output.str().find("{\"ok\":true") == std::string::npos,
            "Tool dialogue leaked progress or raw result JSON");
    require(errors.str().find("network failed") != std::string::npos &&
            errors.str().find("История вызовов и результатов сохранена") != std::string::npos &&
            errors.str().find("При повторе действия могут выполниться снова") != std::string::npos,
            "Tool error status was not reported");
}

void tool_dialogue_history_cases() {
    using llm_core::Role;
    llm_tools::ToolRegistry empty_registry;
    {
        ToolProvider provider;
        auto failed = tool_answer("");
        failed.error = llm_core::Error{llm_core::ErrorCode::Http, "before first batch", 503};
        provider.responses = {failed, tool_answer("next succeeds")};
        std::istringstream input("not saved\nafter failure\n/exit\n");
        std::ostringstream output, errors;
        require(llm_console::run_tool_dialogue(provider, empty_registry, {}, input, output, errors) == 0,
                "Pre-batch error dialogue failed");
        require(provider.requests.size() == 2 && provider.requests[1].size() == 2,
                "History was retained before the first closed batch");
        expect_message(provider.requests[1], 1, Role::User, "after failure");
        require(errors.str().find("Обмен не сохранён") != std::string::npos,
                "Pre-batch error was not reported as unsaved");
    }
    {
        ToolProvider provider;
        auto failed = tool_answer("");
        failed.error = llm_core::Error{llm_core::ErrorCode::Http, "after validation", 503};
        provider.responses = {
            tool_answer("validation progress", {{"invalid-id", "unknown", "{}"}}),
            failed, tool_answer("after validation")
        };
        std::istringstream input("validation only\nnext\n/exit\n");
        std::ostringstream output, errors;
        require(llm_console::run_tool_dialogue(provider, empty_registry, {}, input, output, errors) == 0,
                "Validation-only dialogue failed");
        require(provider.requests.size() == 3 && provider.requests[2].size() == 5,
                "Validation-only closed batch was not retained after error");
        expect_message(provider.requests[2], 1, Role::User, "validation only");
        require(provider.requests[2][2].role == Role::Assistant &&
                provider.requests[2][3].role == Role::Tool, "Validation-only assistant/result history missing");
        expect_message(provider.requests[2], 4, Role::User, "next");
        require(output.str().find("validation progress") == std::string::npos,
                "Validation progress was displayed");
    }
    {
        llm_tools::ToolRegistry registry;
        int effects = 0;
        registry.register_tool<CounterArgs>("increment", "Increment counter",
            [&effects](CounterArgs&) { ++effects; return effects; },
            llm_tools::field("amount", "Increment", &CounterArgs::amount));
        ToolProvider provider;
        provider.responses = {
            tool_answer("", {{"limit-id", "increment", R"({"amount":1})"}}),
            tool_answer("after limit")
        };
        llm_orchestrator::ToolLoopOptions options;
        options.max_model_requests = 1;
        std::istringstream input("limited\nafter\n/exit\n");
        std::ostringstream output, errors;
        require(llm_console::run_tool_dialogue(provider, registry, options, input, output, errors) == 0,
                "Limited dialogue failed");
        require(effects == 0 && provider.requests.size() == 2 && provider.requests[1].size() == 5,
                "Limit batch was executed or not retained");
        require(provider.requests[1][2].role == Role::Assistant &&
                provider.requests[1][3].role == Role::Tool &&
                provider.requests[1][3].content->find("not_executed") != std::string::npos,
                "Limit result was not recorded");
        expect_message(provider.requests[1], 4, Role::User, "after");
    }
    {
        llm_tools::ToolRegistry registry;
        int effects = 0;
        registry.register_tool<CounterArgs>("increment", "Increment counter",
            [&effects](CounterArgs&) { ++effects; return effects; },
            llm_tools::field("amount", "Increment", &CounterArgs::amount));
        ToolProvider provider;
        provider.responses = {
            tool_answer("", {{"clear-id", "increment", R"({"amount":1})"}}),
            tool_answer("before clear"), tool_answer("after clear")
        };
        std::istringstream input("first\n/clear\nsecond\n/exit\n");
        std::ostringstream output, errors;
        require(llm_console::run_tool_dialogue(provider, registry, {}, input, output, errors) == 0,
                "Tool dialogue clear failed");
        require(effects == 1 && provider.requests.size() == 3 && provider.requests[2].size() == 2,
                "Tool clear did not reset history or counter side effect");
        expect_message(provider.requests[2], 1, Role::User, "second");
    }
}

void tool_exit_and_empty_input() {
    llm_tools::ToolRegistry registry;
    ToolProvider provider;
    std::istringstream input("/exit\nnever sent\n");
    std::ostringstream output, errors;
    require(llm_console::run_tool_dialogue(provider, registry, {}, input, output, errors) == 0 &&
            provider.generates == 0, "Exit caused a model request");
    std::istringstream empty;
    require(llm_console::run_tool_dialogue(provider, registry, {}, empty, output, errors) == 0 &&
            provider.generates == 0, "EOF caused a model request");
}

void tool_dialogue_broken_output() {
    llm_tools::ToolRegistry registry;
    ToolProvider provider;
    std::istringstream input("question\n");
    LimitedBuffer initial_buffer(0);
    std::ostream initial_output(&initial_buffer);
    initial_output.exceptions(std::ios::badbit | std::ios::failbit);
    std::ostringstream errors;
    require(llm_console::run_tool_dialogue(provider, registry, {}, input, initial_output, errors) == 1 &&
            provider.generates == 0, "Initial broken output did not stop before provider");
    LimitedBuffer initial_error_buffer(0);
    std::ostream initial_errors(&initial_error_buffer);
    initial_errors.setstate(std::ios::badbit);
    std::istringstream error_input("question\n");
    std::ostringstream initial_error_test_output;
    require(llm_console::run_tool_dialogue(provider, registry, {}, error_input, initial_error_test_output, initial_errors) == 1 &&
            provider.generates == 0, "Initial broken error stream did not stop before provider");

    FailOnSecondSyncBuffer tied_buffer;
    std::ostream tied_output(&tied_buffer);
    std::istringstream tied_input("question\n");
    tied_input.tie(&tied_output);
    std::ostringstream tied_errors;
    require(llm_console::run_tool_dialogue(provider, registry, {}, tied_input, tied_output, tied_errors) == 1 &&
            provider.generates == 0, "Output failure during tied input read did not stop before provider");

    for (const std::string tied_text : {"/exit\n", ""}) {
        FailOnSecondSyncBuffer command_buffer;
        std::ostream command_output(&command_buffer);
        std::istringstream command_input(tied_text);
        command_input.tie(&command_output);
        std::ostringstream command_errors;
        require(llm_console::run_tool_dialogue(provider, registry, {}, command_input,
                                               command_output, command_errors) == 1 &&
                provider.generates == 0,
                "Output failure during tied /exit or EOF read was not reported");
    }

    int effects = 0;
    registry.register_tool<CounterArgs>("increment", "Increment counter",
        [&effects](CounterArgs&) { ++effects; return effects; },
        llm_tools::field("amount", "Increment", &CounterArgs::amount));
    provider.responses = {
        tool_answer("", {{"first-id", "increment", R"({"amount":1})"}}),
        tool_answer("done")
    };
    std::ostringstream expected;
    expected << "Введите сообщение. /clear — очистить историю, /exit — выйти. Очистка истории не отменяет действий инструментов.\n"
             << "Вы: " << "Ассистент: done\n";
    LimitedBuffer between_buffer(expected.str().size());
    std::ostream between_output(&between_buffer);
    between_output.exceptions(std::ios::badbit | std::ios::failbit);
    std::istringstream two_questions("first\nsecond\n");
    require(llm_console::run_tool_dialogue(provider, registry, {}, two_questions, between_output, errors) == 1,
            "Broken output between turns was ignored");
    require(effects == 1 && provider.generates == 2,
            "Provider or tool was called after output failed between turns");

    ToolProvider error_provider;
    int error_effects = 0;
    llm_tools::ToolRegistry error_registry;
    error_registry.register_tool<CounterArgs>("increment", "Increment counter",
        [&error_effects](CounterArgs&) { ++error_effects; return error_effects; },
        llm_tools::field("amount", "Increment", &CounterArgs::amount));
    auto network_failure = tool_answer("");
    network_failure.error = llm_core::Error{llm_core::ErrorCode::Http, "network failed", 503};
    error_provider.responses = {tool_answer("", {{"error-id", "increment", R"({"amount":1})"}}), network_failure};
    LimitedBuffer failed_errors_buffer(0);
    std::ostream failed_errors(&failed_errors_buffer);
    failed_errors.exceptions(std::ios::badbit | std::ios::failbit);
    std::ostringstream error_output;
    std::istringstream error_turns("first\nsecond\n");
    require(llm_console::run_tool_dialogue(error_provider, error_registry, {}, error_turns,
                                           error_output, failed_errors) == 1,
            "Broken error output after a tool turn was ignored");
    require(error_effects == 1 && error_provider.generates == 2,
            "Provider or tool was called after error output failed");
}

llm_core::Response answer(std::string text) {
    llm_core::Response response;
    response.text = std::move(text);
    return response;
}
void expect_message(const std::vector<llm_core::Message>& messages, std::size_t index,
                    llm_core::Role role, const std::string& text) {
    require(messages.at(index).role == role && messages.at(index).content == text,
            "Wrong message role or content");
}
void dialogue_history() {
    using llm_core::Role;
    RecordingProvider provider;
    auto failed = answer("partial text must not be saved");
    failed.error = llm_core::Error{llm_core::ErrorCode::Http, "Context limit", 400};
    provider.responses = {answer("first answer"), failed, answer("third answer"), answer("new answer")};
    llm_core::GenerationConfig config;
    config.reasoning_effort = "none";
    config.max_tokens = 123;
    std::istringstream input("\n \t \nПервый вопрос\nfailed question\nthird question\n /clear \r\nnew question\n /exit \r\nnever sent\n");
    std::ostringstream output, errors;
    require(llm_console::run_dialogue(provider, config, input, output, errors) == 0,
            "Dialogue failed");
    require(provider.requests.size() == 4, "Commands/blank lines/exit sent to provider");
    const auto& first = provider.requests[0];
    require(first.size() == 2 && first[0].role == Role::System && first[0].content && !first[0].content->empty(),
            "Missing system prompt");
    expect_message(first, 1, Role::User, "Первый вопрос");
    const auto& second = provider.requests[1];
    require(second.size() == 4, "Previous exchange not preserved");
    expect_message(second, 1, Role::User, "Первый вопрос");
    expect_message(second, 2, Role::Assistant, "first answer");
    expect_message(second, 3, Role::User, "failed question");
    const auto& third = provider.requests[2];
    require(third.size() == 4, "Failed exchange leaked into history");
    expect_message(third, 2, Role::Assistant, "first answer");
    expect_message(third, 3, Role::User, "third question");
    const auto& reset = provider.requests[3];
    require(reset.size() == 2 && reset[0].content == first[0].content, "Clear removed system or kept history");
    expect_message(reset, 1, Role::User, "new question");
    for (const auto& received : provider.configs) {
        require(received.max_tokens == 123 && received.reasoning_effort == "none", "Generation config lost");
    }
    require(output.str().find("История очищена") != std::string::npos, "No clear feedback");
    require(output.str().find("partial text must not be saved") != std::string::npos,
            "Partial output from failed stream was not displayed");
    require(errors.str().find("HTTP 400") != std::string::npos &&
            errors.str().find("Context limit") != std::string::npos, "Structured error lost");
}

void text_dialogue_rejects_tool_calls() {
    using llm_core::Role;
    for (const bool with_content : {false, true}) {
        TextStreamProvider provider;
        provider.responses = {answer("previous assistant"), {}, answer("after rejection")};
        auto& unexpected = provider.responses[1];
        unexpected.text = with_content ? "partial progress" : "";
        unexpected.assistant_message = llm_core::Message{Role::Assistant,
            with_content ? std::optional<std::string>{"partial progress"} : std::nullopt,
            {{"unexpected-id", "increment", R"({"amount":1})"}}, std::nullopt};

        std::istringstream input("first accepted\nunexpected calls\nafter rejection\n/exit\n");
        std::ostringstream output, errors;
        require(llm_console::run_dialogue(provider, {}, input, output, errors) == 0,
                "Text dialogue failed after rejecting tool calls");
        require(provider.stream_calls == 3 && provider.generate_calls == 0 && provider.requests.size() == 3,
                "Text dialogue retried or used generate instead of stream");
        const auto& next_prompt = provider.requests[2];
        require(next_prompt.size() == 4 && next_prompt[1].role == Role::User &&
                next_prompt[1].content == "first accepted" && next_prompt[2].role == Role::Assistant &&
                next_prompt[2].content == "previous assistant" && next_prompt[2].tool_calls.empty() &&
                next_prompt[3].role == Role::User && next_prompt[3].content == "after rejection",
                "Rejected tool response or its user turn leaked into saved history");
        require(errors.str().find("Ошибка [response_format]") != std::string::npos &&
                errors.str().find("Текстовый режим не исполняет вызовы инструментов") != std::string::npos &&
                errors.str().find("Обмен не сохранён") != std::string::npos,
                "Text dialogue did not report the rejected tool response as InvalidResponse");
        require((output.str().find("partial progress") != std::string::npos) == with_content,
                "Text alongside rejected calls was not preserved as already streamed output");
    }
}
void end_of_input() {
    RecordingProvider provider;
    provider.responses = {answer("")};
    std::istringstream input("last question"); // EOF without newline still processes the message.
    std::ostringstream output, errors;
    require(llm_console::run_dialogue(provider, {}, input, output, errors) == 0, "EOF must exit normally");
    require(provider.requests.size() == 1 && errors.str().empty(), "EOF lost final question");
    std::istringstream empty;
    require(llm_console::run_dialogue(provider, {}, empty, output, errors) == 0, "Empty input failed");
    require(provider.requests.size() == 1, "Empty input caused request");
    std::istringstream broken;
    broken.setstate(std::ios::badbit);
    require(llm_console::run_dialogue(provider, {}, broken, output, errors) == 1, "Read error ignored");
}

void profile_commands_reset_and_preserve_history() {
    LocalApi primary_api;
    LocalApi backup_api;
    auto catalog = load_profiles(profile_document("primary", {
        profile_json("primary", primary_api.url(), "[\"backup\"]"),
        profile_json("backup", backup_api.url())}));
    std::istringstream input("q1\n/models\n/use backup\n/use backup\nq2\n/use unknown\n/use\n/models extra\nq3\n/use primary\nq4\n/exit\n");
    std::ostringstream output, errors;
    require(llm_console::run_profile_dialogue(catalog, {}, input, output, errors,
        [](std::string_view) -> std::optional<std::string> { return std::nullopt; }) == 0,
        "Profile dialogue commands failed");
    const auto primary_requests = primary_api.requests();
    const auto backup_requests = backup_api.requests();
    require(primary_requests.size() == 2 && backup_requests.size() == 2,
            "Profile commands made requests or selected the wrong profile");

    const auto primary_after_switch = nlohmann::json::parse(backup_requests[0]);
    const auto backup_after_noop_and_errors = nlohmann::json::parse(backup_requests[1]);
    const auto primary_after_switch_back = nlohmann::json::parse(primary_requests[1]);
    require(primary_after_switch["messages"].size() == 2 && primary_after_switch["messages"][1]["content"] == "q2",
            "Successful /use did not clear history or command entered prompt");
    require(backup_after_noop_and_errors["messages"].size() == 4 &&
            backup_after_noop_and_errors["messages"][1]["content"] == "q2" &&
            backup_after_noop_and_errors["messages"][3]["content"] == "q3",
            "No-op/failed /use changed history or command entered prompt");
    require(primary_after_switch_back["messages"].size() == 2 &&
            primary_after_switch_back["messages"][1]["content"] == "q4",
            "Switching back did not reset history");
    require(output.str().find("primary | mock-model [выбран]") != std::string::npos &&
            output.str().find("резерв: backup") != std::string::npos &&
            output.str().find(primary_api.url()) == std::string::npos &&
            output.str().find(backup_api.url()) == std::string::npos &&
            output.str().find("Ответил профиль: backup") != std::string::npos,
            "/models or actual profile output was incorrect or exposed URL");
    require(errors.str().find("/use unknown") == std::string::npos &&
            errors.str().find("/models extra") == std::string::npos,
            "Profile command text leaked into errors");
}

void profile_use_missing_key_preserves_state() {
    LocalApi primary_api;
    auto catalog = load_profiles(profile_document("primary", {
        profile_json("primary", primary_api.url()),
        profile_json("backup", "https://backup.example/v1", "[]", "SYNTHETIC_MISSING_KEY")}));
    int lookups = 0;
    std::istringstream input("q1\n/use backup\nq2\n/exit\n");
    std::ostringstream output, errors;
    require(llm_console::run_profile_dialogue(catalog, {}, input, output, errors,
        [&](std::string_view name) -> std::optional<std::string> {
            ++lookups;
            require(name == "SYNTHETIC_MISSING_KEY", "Unexpected environment lookup");
            return std::nullopt;
        }) == 0, "Failed /use interrupted dialogue");
    const auto requests = primary_api.requests();
    require(lookups == 1 && requests.size() == 2, "Failed /use replaced the active profile");
    const auto second = nlohmann::json::parse(requests[1]);
    require(second["messages"].size() == 4 && second["messages"][1]["content"] == "q1" &&
            second["messages"][3]["content"] == "q2", "Failed /use did not preserve history");
    require(errors.str().find("SYNTHETIC_MISSING_KEY") == std::string::npos,
            "Missing key name leaked into profile error");
}

void profile_fallback_and_safe_errors() {
    LocalApi unavailable_primary(503, R"({"error":{"message":"SYNTHETIC_SECRET_SERVER_TEXT"}})");
    LocalApi backup_api;
    auto catalog = load_profiles(profile_document("primary", {
        profile_json("primary", unavailable_primary.url(), "[\"backup\"]"),
        profile_json("backup", backup_api.url())}));
    std::istringstream input("hello\n/exit\n");
    std::ostringstream output, errors;
    require(llm_console::run_profile_dialogue(catalog, {}, input, output, errors,
        [](std::string_view) -> std::optional<std::string> { return std::nullopt; }) == 0,
        "Profile fallback dialogue failed");
    require(unavailable_primary.requests().size() == 1 && backup_api.requests().size() == 1 &&
            output.str().find("Ответил профиль: backup") != std::string::npos,
            "Fallback answer profile was not reported");

    LocalApi error_api(401, R"({"error":{"message":"SYNTHETIC_SECRET_SERVER_TEXT"}})");
    auto error_catalog = load_profiles(profile_document("private", {profile_json("private", error_api.url())}));
    std::istringstream error_input("question\n/exit\n");
    std::ostringstream error_output, safe_errors;
    require(llm_console::run_profile_dialogue(error_catalog, {}, error_input, error_output, safe_errors,
        [](std::string_view) -> std::optional<std::string> { return std::nullopt; }) == 0,
        "Profile error dialogue failed");
    require(safe_errors.str().find("[http]") != std::string::npos &&
            safe_errors.str().find("HTTP 401") != std::string::npos &&
            safe_errors.str().find("профиль: private") != std::string::npos &&
            safe_errors.str().find("SYNTHETIC_SECRET_SERVER_TEXT") == std::string::npos,
            "Profile error exposed raw server message or hid status/profile");
}

void profile_tool_turn_bypasses_fallback() {
    LocalApi primary_api(503, R"({"error":{"message":"SYNTHETIC_SECRET_TOOL"}})");
    LocalApi backup_api;
    auto catalog = load_profiles(profile_document("primary", {
        profile_json("primary", primary_api.url(), "[\"backup\"]"),
        profile_json("backup", backup_api.url())}));
    llm_tools::ToolRegistry empty_registry;
    std::istringstream input("tool question\n/exit\n");
    std::ostringstream output, errors;
    require(llm_console::run_profile_tool_dialogue(catalog, empty_registry, {}, input, output, errors,
        [](std::string_view) -> std::optional<std::string> { return std::nullopt; }) == 0,
        "Profile tool dialogue failed");
    require(primary_api.requests().size() == 1 && backup_api.requests().empty(),
            "Tool turn fell back despite required primary-only mode");
    require(errors.str().find("SYNTHETIC_SECRET_TOOL") == std::string::npos,
            "Profile tool error exposed raw server message");
}
} // namespace
int main() {
    try {
        dialogue_history();
        text_dialogue_rejects_tool_calls();
        end_of_input();
        tool_dialogue();
        tool_exit_and_empty_input();
        tool_dialogue_broken_output();
        tool_dialogue_history_cases();
        profile_commands_reset_and_preserve_history();
        profile_use_missing_key_preserves_state();
        profile_fallback_and_safe_errors();
        profile_tool_turn_bypasses_fallback();
        std::cout << "Dialogue tests passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
