#include "CloudProvider.hpp"
#include "FallbackOrchestrator.hpp"
#include "ToolRegistry.hpp"
#include "ToolLoop.hpp"
#include "ProviderRouter.hpp"
#include "httplib.h"
#include "json.hpp"
#include <algorithm>
#include <chrono>
#include <iostream>
#include <limits>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <utility>

using json = nlohmann::json;
using namespace llm_core;

struct CounterArguments {};
int registered_calls = 0;
namespace llm_tools {
template <> struct ObjectSchema<CounterArguments> {
    static auto fields() { return std::tuple{}; }
};
}

namespace {
void require(bool value, const char* message) {
    if (!value) throw std::runtime_error(message);
}
const std::vector<Message> prompt = {{Role::System, "system"}, {Role::User, "user"},
                                     {Role::Assistant, "assistant"}};

struct CapturedRequest { std::string path; std::string body; std::string authorization; };

class FakeServer {
public:
    explicit FakeServer(std::string body, int status = 200)
        : FakeServer(std::vector<std::string>{std::move(body)}, status) {}
    explicit FakeServer(std::vector<std::string> bodies, int status = 200)
        : bodies_(std::move(bodies)), status_(status) {
        server_.Post(".*", [this](const httplib::Request& req, httplib::Response& res) {
            std::string body;
            {
                std::lock_guard lock(mutex_);
                requests_.push_back({req.path, req.body, req.get_header_value("Authorization")});
                const auto index = requests_.size() - 1;
                body = bodies_.at((std::min)(index, bodies_.size() - 1));
            }
            res.status = status_;
            res.set_content(body, "application/json");
        });
        port_ = server_.bind_to_any_port("127.0.0.1");
        require(port_ > 0, "Cannot bind fake server");
        worker_ = std::thread([this] { server_.listen_after_bind(); });
        server_.wait_until_ready();
        if (!server_.is_running()) {
            worker_.join();
            throw std::runtime_error("Cannot start fake server");
        }
    }
    ~FakeServer() { server_.stop(); worker_.join(); }
    std::string url(const std::string& prefix = {}) const {
        return "http://127.0.0.1:" + std::to_string(port_) + prefix;
    }
    std::vector<CapturedRequest> requests() {
        std::lock_guard lock(mutex_);
        return requests_;
    }
private:
    httplib::Server server_;
    std::thread worker_;
    std::mutex mutex_;
    std::vector<CapturedRequest> requests_;
    std::vector<std::string> bodies_;
    int status_ = 200;
    int port_ = 0;
};

class FakeStreamServer {
public:
    explicit FakeStreamServer(std::string body, int status = 200, std::size_t fragment_size = 7,
                              bool truncate = false)
        : FakeStreamServer(std::vector<std::string>{std::move(body)}, status, fragment_size, truncate) {}
    explicit FakeStreamServer(std::vector<std::string> bodies, int status = 200, std::size_t fragment_size = 7,
                              bool truncate = false)
        : bodies_(std::move(bodies)), status_(status), fragment_size_(fragment_size), truncate_(truncate) {
        server_.Post(".*", [this](const httplib::Request& req, httplib::Response& res) {
            std::string body;
            {
                std::lock_guard lock(mutex_);
                requests_.push_back({req.path, req.body, req.get_header_value("Authorization")});
                body = bodies_[std::min(requests_.size() - 1, bodies_.size() - 1)];
            }
            res.status = status_;
            if (status_ != 200) {
                res.set_content(body, "application/json");
                return;
            }
            if (truncate_) {
                res.set_content_provider(body.size() + 64, "text/event-stream",
                    [body](std::size_t, std::size_t, httplib::DataSink& sink) {
                        sink.write(body.data(), body.size());
                        return false;
                    });
                return;
            }
            res.set_chunked_content_provider("text/event-stream",
                [this, body = std::move(body)](std::size_t offset, httplib::DataSink& sink) {
                    if (offset >= body.size()) {
                        sink.done();
                        return true;
                    }
                    const auto count = (std::min)(fragment_size_, body.size() - offset);
                    if (!sink.write(body.data() + offset, count)) return false;
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                    return true;
                });
        });
        port_ = server_.bind_to_any_port("127.0.0.1");
        require(port_ > 0, "Cannot bind fake stream server");
        worker_ = std::thread([this] { server_.listen_after_bind(); });
        server_.wait_until_ready();
        if (!server_.is_running()) {
            worker_.join();
            throw std::runtime_error("Cannot start fake stream server");
        }
    }
    ~FakeStreamServer() { server_.stop(); worker_.join(); }
    std::string url() const { return "http://127.0.0.1:" + std::to_string(port_) + "/v1"; }
    CapturedRequest request(std::size_t index = 0) {
        std::lock_guard lock(mutex_);
        return requests_.at(index);
    }
    std::size_t request_count() {
        std::lock_guard lock(mutex_);
        return requests_.size();
    }
private:
    httplib::Server server_;
    std::thread worker_;
    std::mutex mutex_;
    std::vector<CapturedRequest> requests_;
    std::vector<std::string> bodies_;
    int status_;
    std::size_t fragment_size_;
    bool truncate_;
    int port_ = 0;
};

json success_body() {
    return {{"model", "server-model"}, {"choices", {{{"message", {{"role", "assistant"},
        {"content", "Ошибка в примере — обычный ответ"}}}}}},
        {"usage", {{"prompt_tokens", 12}, {"completion_tokens", 7}}}};
}

json tool_call(const std::string& id, const std::string& name, const std::string& arguments) {
    return {{"id", id}, {"type", "function"},
            {"function", {{"name", name}, {"arguments", arguments}}}};
}

json tool_response(json message, bool include_role = true) {
    if (include_role && !message.contains("role")) message["role"] = "assistant";
    return {{"choices", {{{"message", std::move(message)}}}},
            {"model", "tool-model"}, {"usage", {{"prompt_tokens", 9}, {"completion_tokens", 4}}}};
}

void wire_tests() {
    FakeServer server(success_body().dump());
    GenerationConfig settings;
    settings.temperature = 0.25f;
    settings.max_tokens = 123;
    settings.top_p = 0.75f;
    settings.stop_sequences = {"STOP", "END"};
    settings.reasoning_effort = "none";
    llm_providers::CloudProvider provider({"test-key", server.url("/openai/v1/"), "requested-model"});
    const auto response = provider.generate(prompt, settings);
    require(response.ok() && response.text.find("Ошибка") != std::string::npos && response.assistant_message &&
            response.assistant_message->content == response.text && response.assistant_message->role == Role::Assistant,
            "Valid text or full assistant response was lost");
    require(response.model_name == "server-model" && response.prompt_tokens == 12 && response.completion_tokens == 7,
            "Response metadata missing");
    const auto capture = server.requests().at(0);
    const auto request = json::parse(capture.body);
    require(capture.path == "/openai/v1/chat/completions", "API prefix not respected");
    require(capture.authorization == "Bearer test-key", "Authorization missing");
    require(request.at("model") == "requested-model" && request.at("max_tokens") == 123 && request.at("stream") == false,
            "Core generation settings corrupted");
    require(request.at("temperature") == 0.25 && request.at("top_p") == 0.75 &&
            request.at("stop") == json::array({"STOP", "END"}) && request.at("reasoning_effort") == "none",
            "Optional generation settings missing");
    require(request.at("messages").at(0).at("role") == "system" &&
            request.at("messages").at(1).at("role") == "user" &&
            request.at("messages").at(2).at("role") == "assistant", "Role serialization failed");

    for (const auto& prefix : {std::string{}, std::string{"/"}, std::string{"/v1/"}}) {
        llm_providers::CloudProvider local({"", server.url(prefix), "local-model"});
        require(local.generate(prompt, {}).ok(), "Local request failed");
        const auto captured = server.requests().back();
        const auto body = json::parse(captured.body);
        require(captured.path == "/v1/chat/completions", "Host-only URL compatibility failed");
        require(captured.authorization.empty(), "Empty key produced Authorization header");
        require(!body.contains("reasoning_effort") && !body.contains("top_p") && !body.contains("stop"),
                "Unset optional fields must be omitted");
    }

    llm_tools::ToolRegistry registry;
    registry.register_tool<CounterArguments>("count", "Increment a test counter", [](const CounterArguments&) {
        ++registered_calls;
    });
    registered_calls = 0;
    GenerationConfig with_tools;
    with_tools.tools = registry.definitions();
    const auto calls = json::array({tool_call("call-a", "count", "{}"), tool_call("call-b", "missing", "{" )});
    FakeServer tool_server(tool_response({{"content", "Сначала вызовы"}, {"tool_calls", calls}}).dump());
    llm_providers::CloudProvider tool_provider({"", tool_server.url("/v1"), "model"});
    const auto tool_response_result = tool_provider.generate(prompt, with_tools);
    require(tool_response_result.ok() && tool_response_result.text == "Сначала вызовы" &&
            tool_response_result.assistant_message && tool_response_result.assistant_message->content == "Сначала вызовы" &&
            tool_response_result.assistant_message->tool_calls.size() == 2,
            "Assistant text/tool calls were not retained together");
    require(tool_response_result.assistant_message->tool_calls[1].name == "missing" &&
            tool_response_result.assistant_message->tool_calls[1].arguments_json == "{",
            "Unknown tool name or raw arguments were changed");
    require(tool_response_result.prompt_tokens == 9 && tool_response_result.completion_tokens == 4 &&
            tool_response_result.model_name == "tool-model", "Tool response metadata missing");
    const auto tool_request = json::parse(tool_server.requests().at(0).body);
    require(tool_request.at("tools") == registry.definitions(), "Definitions were not sent as a JSON array");
    require(registered_calls == 0, "HTTP parsing executed a registered tool");

    const auto loop_first = tool_response({{"content", "working"}, {"tool_calls", json::array({
        tool_call("loop-call", "count", "{}")})}}).dump();
    const auto loop_final = tool_response({{"content", "loop done"}}).dump();
    FakeServer loop_server(std::vector<std::string>{loop_first, loop_final});
    llm_providers::CloudProvider loop_provider({"", loop_server.url("/v1"), "model"});
    registered_calls = 0;
    const auto loop_result = llm_orchestrator::run_tool_turn(loop_provider, registry, {}, "run");
    const auto loop_requests = loop_server.requests();
    require(loop_result.response.ok() && loop_result.response.text == "loop done" &&
            loop_result.history.size() == 4 && registered_calls == 1 && loop_requests.size() == 2,
            "HTTP provider did not complete one tool-call round trip");
    const auto loop_second_request = json::parse(loop_requests[1].body).at("messages");
    require(loop_second_request.back().at("role") == "tool" &&
            loop_second_request.back().at("tool_call_id") == "loop-call" &&
            json::parse(loop_second_request.back().at("content").get<std::string>()).at("ok") == true,
            "HTTP loop did not send the matching tool result on the next request");

    const std::vector<Message> rich_prompt = {
        {Role::System, "system"}, {Role::User, "user"},
        {Role::Assistant, std::nullopt, {{"call-a", "count", "{"}}, std::nullopt},
        {Role::Tool, "{\"ok\":true,\"result\":null}", {}, "call-a"},
        {Role::User, "next"}};
    FakeServer history_server(success_body().dump());
    llm_providers::CloudProvider history_provider({"", history_server.url("/v1"), "model"});
    require(history_provider.generate(rich_prompt, {}).ok(), "Closed tool history was rejected");
    const auto history_wire = json::parse(history_server.requests().at(0).body).at("messages");
    require(history_wire[2].at("content").is_null() && history_wire[2].at("tool_calls")[0].at("id") == "call-a" &&
            history_wire[2].at("tool_calls")[0].at("function").at("arguments") == "{" &&
            history_wire[3].at("role") == "tool" && history_wire[3].at("tool_call_id") == "call-a" &&
            history_wire[3].at("content") == "{\"ok\":true,\"result\":null}",
            "Tool history wire format or call/result association changed");

    with_tools.tools = json::array();
    FakeServer empty_tools_server(success_body().dump());
    llm_providers::CloudProvider empty_tools_provider({"", empty_tools_server.url("/v1"), "model"});
    require(empty_tools_provider.generate(prompt, with_tools).ok() &&
            !json::parse(empty_tools_server.requests().at(0).body).contains("tools"),
            "Empty definitions should be omitted");
}

void check_error(const Response& response, ErrorCode code) {
    require(!response.ok() && response.error->code == code, "Wrong error category");
    require(response.text.empty(), "Error leaked into generated text");
    require(!response.assistant_message, "Failed response published a complete assistant message");
}

void protocol_tests() {
    for (const int status : {401, 429, 500}) {
        FakeServer server(R"({"error":{"message":"test failure"}})", status);
        llm_providers::CloudProvider provider({"", server.url("/v1"), "model"});
        const auto result = provider.generate(prompt, {});
        check_error(result, ErrorCode::Http);
        require(result.error->http_status == status && result.error->message.find("test failure") != std::string::npos,
                "HTTP status/details missing");
    }
    {
        FakeServer server("<html>unavailable</html>", 503);
        llm_providers::CloudProvider provider({"", server.url(), "model"});
        check_error(provider.generate(prompt, {}), ErrorCode::Http);
    }
    std::vector<std::string> malformed = {
        "not JSON", "[]", "{}", R"({"choices":[]})", R"({"choices":[{"message":{}}]})",
        R"({"choices":[{"message":{"content":null}}]})",
        R"({"choices":[{"message":{"content":123}}]})",
        R"({"choices":[{"message":{"content":"","tool_calls":[{"id":"call"}]}}]})"
    };
    for (const auto& count : {json(-1), json(1.5), json("12"), json(true), json(std::numeric_limits<std::uint64_t>::max())}) {
        auto data = success_body();
        data["usage"]["prompt_tokens"] = count;
        malformed.push_back(data.dump());
    }
    for (const auto& body : malformed) {
        FakeServer server(body);
        llm_providers::CloudProvider provider({"", server.url(), "model"});
        check_error(provider.generate(prompt, {}), ErrorCode::InvalidResponse);
    }
    {
        FakeServer server(R"({"choices":[{"message":{"content":""}}]})");
        llm_providers::CloudProvider provider({"", server.url(), "fallback-model"});
        const auto result = provider.generate(prompt, {});
        require(result.ok() && result.text.empty() && result.model_name == "fallback-model", "Minimal valid response rejected");
    }
    for (const auto& message : {
             json{{"content", nullptr}, {"tool_calls", json::array({tool_call("call-a", "unknown", "{" )})}},
             json{{"content", "text"}, {"tool_calls", json::array({tool_call("call-a", "sum", "42")})}},
             json{{"content", "text"}, {"tool_calls", json::array({tool_call("call-a", "sum", "{}"),
                                                                       tool_call("call-b", "sum", "{}")})}}}) {
        FakeServer server(tool_response(message, false).dump(), 200);
        llm_providers::CloudProvider provider({"", server.url(), "model"});
        const auto response = provider.generate(prompt, {});
        require(response.ok() && response.assistant_message && response.assistant_message->role == Role::Assistant &&
                response.assistant_message->tool_calls.size() >= 1,
                "Missing role, null content, raw JSON, or multiple tool calls rejected");
    }
    for (const auto& message : {
             json{{"role", "user"}, {"content", "bad"}},
             json{{"role", "assistant"}, {"content", nullptr}},
             json{{"role", "assistant"}, {"content", "text"}, {"tool_calls", "bad"}},
             json{{"role", "assistant"}, {"content", nullptr}, {"tool_calls", json::array({tool_call("", "sum", "{}")})}},
             json{{"role", "assistant"}, {"content", "text"}, {"tool_calls", json::array({tool_call("same", "sum", "{}"), tool_call("same", "sum", "{}")})}},
             json{{"role", "assistant"}, {"content", "text"}, {"tool_calls", json::array({json{{"id", "call-a"}, {"type", "function"},
                 {"function", {{"name", 3}, {"arguments", "{}"}}}}})}},
             json{{"role", "assistant"}, {"content", "text"}, {"tool_calls", json::array({json{{"id", "call-a"}, {"type", "function"},
                 {"function", {{"name", "sum"}, {"arguments", 3}}}}})}},
             json{{"role", "assistant"}, {"content", "text"}, {"tool_calls", json::array({tool_call("call-a", "sum", "{}"), json{{"id", "call-b"}}})}}}) {
        FakeServer server(tool_response(message).dump(), 200);
        llm_providers::CloudProvider provider({"", server.url(), "model"});
        const auto response = provider.generate(prompt, {});
        require(!response.ok() && response.error->code == ErrorCode::InvalidResponse && !response.assistant_message,
                "Malformed tool response was accepted or partially published");
    }
}

void network_tests() {
    for (const auto& url : {"", "ftp://localhost", "http://", "http://localhost:99999", "http://localhost:0",
                           "http://localhost/v1?key=x", "http://user:key@localhost"}) {
        llm_providers::CloudProvider provider({"", url, "model"});
        check_error(provider.generate(prompt, {}), ErrorCode::InvalidConfiguration);
    }
    llm_providers::CloudProvider invalid_model({"", "http://127.0.0.1:1", ""});
    check_error(invalid_model.generate(prompt, {}), ErrorCode::InvalidConfiguration);
    llm_providers::CloudProvider invalid_input({"", "http://127.0.0.1:1", "model"});
    GenerationConfig settings;
    settings.temperature = std::numeric_limits<float>::quiet_NaN();
    check_error(invalid_input.generate(prompt, settings), ErrorCode::InvalidConfiguration);
    check_error(invalid_input.generate({{Role::User, std::string(1, '\xFF')}}, {}), ErrorCode::InvalidConfiguration);
    httplib::Server unused;
    const int port = unused.bind_to_any_port("127.0.0.1");
    require(port > 0, "Cannot reserve closed port");
    unused.stop();
    llm_providers::CloudProvider unavailable({"", "http://127.0.0.1:" + std::to_string(port), "model"});
    const auto response = unavailable.generate(prompt, {});
    check_error(response, ErrorCode::Network);
    require(!response.error->http_status, "Network error must not have HTTP status");

    for (const auto& invalid_definitions : {json::array({json{{"type", 3}, {"function", {{"name", "f"}, {"parameters", json::object()}}}}}),
             json::array({json{{"type", nullptr}, {"function", {{"name", "f"}, {"parameters", json::object()}}}}}),
             json::array({json{{"type", "function"}, {"function", {{"name", ""}, {"parameters", json::object()}}}}}),
             json::array({json{{"type", "function"}, {"function", {{"name", "f"}, {"parameters", json::object()}}}},
             json{{"type", "function"}, {"function", {{"name", "duplicate"}, {"parameters", json::object()}}}},
             json{{"type", "function"}, {"function", {{"name", "duplicate"}, {"parameters", json::object()}}}}})}) {
        FakeServer server(success_body().dump());
        llm_providers::CloudProvider provider({"", server.url(), "model"});
        GenerationConfig config;
        config.tools = invalid_definitions;
        const auto invalid = provider.generate(prompt, config);
        require(!invalid.ok() && invalid.error->code == ErrorCode::InvalidConfiguration && server.requests().empty(),
                "Invalid definitions reached HTTP or escaped validation");
    }
    for (const auto& invalid_history : {
             std::vector<Message>{{Role::User, "user", {{"call-a", "sum", "{}"}}}},
             std::vector<Message>{{Role::Tool, "{}", {}, "orphan"}},
             std::vector<Message>{{Role::Assistant, std::nullopt, {{"call-a", "sum", "{}"}}, std::nullopt},
                                  {Role::Tool, "{}", {}, "other"}}}) {
        FakeServer server(success_body().dump());
        llm_providers::CloudProvider provider({"", server.url(), "model"});
        const auto invalid = provider.generate(invalid_history, {});
        require(!invalid.ok() && invalid.error->code == ErrorCode::InvalidConfiguration && server.requests().empty(),
                "Invalid request history reached HTTP");
    }
}

std::string sse_data(const std::string& json_text) { return "data: " + json_text + "\r\n\r\n"; }

void stream_tests() {
    const std::string first = sse_data(R"({"id":"chunk","model":"stream-model","choices":[{"delta":{"content":"Привет "}}]})");
    const std::string second = sse_data(R"({"choices":[{"delta":{"content":"мир"}}]})");
    const std::string finish = sse_data(R"({"choices":[{"delta":{},"finish_reason":"stop"}]})");
    const std::string usage = sse_data(R"({"choices":[],"usage":{"prompt_tokens":4,"completion_tokens":3}})");
    const std::string done = "data: [DONE]\r\n\r\n";
    {
        FakeStreamServer unavailable(R"({"error":{"message":"temporarily unavailable"}})", 503);
        FakeStreamServer backup(first + done);
        auto primary = std::make_shared<llm_providers::CloudProvider>(ClientConfig{"", unavailable.url(), "model"});
        auto secondary = std::make_shared<llm_providers::CloudProvider>(ClientConfig{"", backup.url(), "model"});
        llm_orchestrator::ProviderRouter router;
        require(!router.configure_chain({{"primary", primary}, {"backup", secondary}}), "Router configuration failed");
        std::string visible;
        const auto response = router.stream(prompt, {}, [&visible](const std::string& chunk) { visible += chunk; return true; });
        require(response.ok() && visible == "Привет " && unavailable.request_count() == 1 && backup.request_count() == 1 &&
                router.successful_profile_id() == "backup", "SSE HTTP failure did not fall back");
    }
    {
        FakeStreamServer interrupted(first, 200, 13, true);
        FakeStreamServer backup(first + done);
        auto primary = std::make_shared<llm_providers::CloudProvider>(ClientConfig{"", interrupted.url(), "model"});
        auto secondary = std::make_shared<llm_providers::CloudProvider>(ClientConfig{"", backup.url(), "model"});
        llm_orchestrator::ProviderRouter router;
        require(!router.configure_chain({{"primary", primary}, {"backup", secondary}}), "Router configuration failed");
        std::string visible;
        const auto response = router.stream(prompt, {}, [&visible](const std::string& chunk) { visible += chunk; return true; });
        require(!response.ok() && response.error->code == ErrorCode::Network && response.text == "Привет " &&
                visible == response.text && interrupted.request_count() == 1 && backup.request_count() == 0,
                "Partial SSE response incorrectly fell back");
    }
    {
        FakeStreamServer primary_server(first + done);
        FakeStreamServer backup_server(first + done);
        auto primary = std::make_shared<llm_providers::CloudProvider>(ClientConfig{"", primary_server.url(), "model"});
        auto secondary = std::make_shared<llm_providers::CloudProvider>(ClientConfig{"", backup_server.url(), "model"});
        llm_orchestrator::ProviderRouter router;
        require(!router.configure_chain({{"primary", primary}, {"backup", secondary}}), "Router configuration failed");
        const auto response = router.stream(prompt, {}, [](const std::string&) { return false; });
        require(!response.ok() && response.error->code == ErrorCode::Cancelled && primary_server.request_count() == 1 &&
                backup_server.request_count() == 0, "Stream cancellation incorrectly fell back");
    }
    {
        FakeStreamServer server(": heartbeat\r\n" + first + second + finish + usage + done, 200, 5);
        llm_providers::CloudProvider provider({"stream-key", server.url(), "model"});
        GenerationConfig settings;
        settings.reasoning_effort = "none";
        std::vector<std::string> chunks;
        const auto result = provider.stream(prompt, settings, [&chunks](const std::string& chunk) {
            chunks.push_back(chunk);
            return true;
        });
        require(result.ok() && result.text == "Привет мир", "SSE chunks were not decoded");
        require(result.assistant_message && result.assistant_message->content == "Привет мир" &&
                result.assistant_message->tool_calls.empty(), "Completed text SSE omitted its assistant message");
        require(chunks == std::vector<std::string>({"Привет ", "мир"}), "Callback boundaries/content incorrect");
        require(result.model_name == "stream-model" && result.prompt_tokens == 4 && result.completion_tokens == 3,
                "SSE response metadata missing");
        const auto captured = server.request();
        require(captured.path == "/v1/chat/completions" && captured.authorization == "Bearer stream-key",
                "SSE HTTP request headers/path incorrect");
        const auto request = json::parse(captured.body);
        require(request.at("stream") == true && request.at("reasoning_effort") == "none",
                "SSE request parameters missing");
    }
    {
        FakeStreamServer server(first + second + done, 200, 4);
        llm_providers::CloudProvider provider({"", server.url(), "model"});
        std::vector<std::string> chunks;
        const auto result = provider.stream(prompt, {}, [&chunks](const std::string& chunk) {
            chunks.push_back(chunk);
            return chunks.size() < 1;
        });
        require(!result.ok() && result.error->code == ErrorCode::Cancelled && result.text == "Привет ",
                "Callback cancellation contract failed");
        require(!result.assistant_message, "Cancelled SSE published a complete assistant message");
        require(chunks.size() == 1, "Stream continued after callback cancellation");
    }
    for (const auto& malformed : {std::string{"data: {broken}\n\n"},
                                  sse_data(R"({"choices":[{"delta":{"content":"part"}}]})") + "data: {broken}\n\n",
                                  sse_data(R"({"choices":[{"delta":{"tool_calls":[{"index":0}]}}]})")}) {
        FakeStreamServer server(malformed, 200, 9);
        llm_providers::CloudProvider provider({"", server.url(), "model"});
        const auto result = provider.stream(prompt, {}, [](const std::string&) { return true; });
        require(!result.ok() && result.error->code == ErrorCode::InvalidResponse,
                "Malformed/unsupported SSE event accepted");
    }
    {
        FakeStreamServer server(first, 200, 13); // EOF without [DONE]
        llm_providers::CloudProvider provider({"", server.url(), "model"});
        const auto result = provider.stream(prompt, {}, [](const std::string&) { return true; });
        require(!result.ok() && result.error->code == ErrorCode::InvalidResponse && result.text == "Привет ",
                "Missing [DONE] was accepted or partial text lost");
        require(!result.assistant_message, "Incomplete SSE published a complete assistant message");
    }
    {
        const auto event = [](json choice) { return sse_data(json{{"choices", json::array({std::move(choice)})}}.dump()); };
        const auto call_delta = [&](json delta, json reason = nullptr) {
            json choice = {{"delta", std::move(delta)}};
            if (!reason.is_null()) choice["finish_reason"] = std::move(reason);
            return event(std::move(choice));
        };
        const auto batch = call_delta({{"role", "assistant"}, {"content", "progress"}, {"tool_calls", json::array({
            json{{"index", 9}, {"id", "later"}, {"type", "function"},
                 {"function", {{"name", "count"}, {"arguments", "{"}}}}})}}) +
            call_delta({{"tool_calls", json::array({json{{"index", 2}, {"id", "earlier"}, {"type", "function"},
                {"function", {{"name", "count"}, {"arguments", "{}"}}}}})}}) +
            call_delta({{"tool_calls", json::array({json{{"index", 9}, {"function", {{"arguments", "}"}}}}})}}, "tool_calls") +
            sse_data(R"({"id":"stream-id","object":"chat.completion.chunk","created":1730000000,"model":"usage-model","choices":[],"usage":{"prompt_tokens":2,"completion_tokens":3}})") + done;
        FakeStreamServer server(batch, 200, 2);
        llm_providers::CloudProvider provider({"", server.url(), "model"});
        std::string shown;
        const auto result = provider.stream(prompt, {}, [&shown](const std::string& chunk) { shown += chunk; return true; });
        require(result.ok() && shown == "progress" && result.assistant_message &&
                result.assistant_message->content == "progress" &&
                result.assistant_message->tool_calls.size() == 2 &&
                result.assistant_message->tool_calls[0].id == "earlier" &&
                result.assistant_message->tool_calls[1].arguments_json == "{}" && result.prompt_tokens == 2 &&
                result.model_name == "usage-model",
                "Sparse/out-of-order SSE calls or same-event final delta were not assembled");
    }
    {
        const auto call = [](json fragment) {
            return sse_data(json{{"choices", json::array({{{"delta", {{"tool_calls", json::array({std::move(fragment)})}}}}})}}.dump());
        };
        const auto valid_call = call({{"index", 0}, {"id", "x"}, {"type", "function"},
            {"function", {{"name", "f"}, {"arguments", "not-json"}}}});
        const auto tool_finish = sse_data(R"({"choices":[{"delta":{},"finish_reason":"tool_calls"}]})");
        const std::vector<std::string> malformed = {
            valid_call + done, // Calls require finish_reason=tool_calls.
            valid_call + sse_data(R"({"choices":[{"delta":{},"finish_reason":"stop"}]})") + done,
            call({{"index", -1}}),
            call({{"index", 0}, {"id", "x"}, {"type", 4}}) + tool_finish + done,
            call({{"index", 0}, {"function", {{"arguments", nullptr}}}}) + tool_finish + done,
            call({{"index", 0}, {"id", "x"}}) + call({{"index", 0}, {"id", "y"}}) + tool_finish + done,
            sse_data(R"({"choices":[{"index":1,"delta":{}}]})") + done,
            sse_data(R"({"choices":[{"index":"0","delta":{}}]})") + done,
            sse_data(R"({"choices":[{"delta":{}},{"delta":{}}]})") + done,
            sse_data(R"({"choices":[{"delta":{"tool_calls":null}}]})") + done,
            sse_data(R"({"choices":[{"delta":{"role":null}}]})") + done,
            call({{"index", 0}, {"id", "x"}, {"type", "function"}, {"function", {{"name", "f"}}}}) + tool_finish + done,
            sse_data(R"({"choices":[{"delta":{"content":"x"},"finish_reason":"length"}]})") + done,
            finish + sse_data(R"({"choices":[{"delta":{"content":"late"}}]})") + done,
            tool_finish + call({{"index", 0}, {"id", "late"}}) + done,
            finish + sse_data(R"({"choices":[{"delta":{"role":"assistant"}}]})") + done
        };
        for (const auto& body : malformed) {
            FakeStreamServer server(body, 200, 9);
            llm_providers::CloudProvider provider({"", server.url(), "model"});
            const auto result = provider.stream(prompt, {}, [](const std::string&) { return true; });
            require(!result.ok() && result.error->code == ErrorCode::InvalidResponse && !result.assistant_message,
                    "Malformed SSE calls, choices, role, or finish state were accepted");
        }
        FakeStreamServer invalid_json_server(valid_call + tool_finish + done);
        llm_providers::CloudProvider invalid_json_provider({"", invalid_json_server.url(), "model"});
        const auto invalid_json = invalid_json_provider.stream(prompt, {}, [](const std::string&) { return true; });
        require(invalid_json.ok() && invalid_json.assistant_message &&
                invalid_json.assistant_message->tool_calls[0].arguments_json == "not-json",
                "Provider parsed tool arguments instead of preserving completed raw JSON text");
        FakeStreamServer empty_arguments_server(call({{"index", 0}, {"id", "empty"}, {"type", "function"},
            {"function", {{"name", "f"}, {"arguments", ""}}}}) + tool_finish + done);
        llm_providers::CloudProvider empty_arguments_provider({"", empty_arguments_server.url(), "model"});
        const auto empty_arguments = empty_arguments_provider.stream(prompt, {}, [](const std::string&) { return true; });
        require(empty_arguments.ok() && empty_arguments.assistant_message &&
                empty_arguments.assistant_message->tool_calls.size() == 1 &&
                empty_arguments.assistant_message->tool_calls[0].arguments_json.empty(),
                "Present empty arguments field was mistaken for an omitted field");
    }
    {
        const auto interrupted = first + "data: {\"choices\":[";
        FakeStreamServer server(interrupted, 200, 13, true);
        llm_providers::CloudProvider provider({"", server.url(), "model"});
        const auto result = provider.stream(prompt, {}, [](const std::string&) { return true; });
        require(!result.ok() && result.error->code == ErrorCode::Network && result.text == "Привет ",
                "Mid-stream network interruption was not reported with partial text");
        require(!result.assistant_message, "Interrupted SSE published a complete assistant message");
    }
    {
        FakeStreamServer server(R"({"error":{"message":"rate limited"}})", 429);
        llm_providers::CloudProvider provider({"", server.url(), "model"});
        const auto result = provider.stream(prompt, {}, [](const std::string&) { return true; });
        require(!result.ok() && result.error->code == ErrorCode::Http && result.error->http_status == 429 &&
                result.error->message.find("rate limited") != std::string::npos, "SSE HTTP error lost");
    }
    httplib::Server unused;
    const int port = unused.bind_to_any_port("127.0.0.1");
    require(port > 0, "Cannot reserve closed streaming port");
    unused.stop();
    llm_providers::CloudProvider unavailable({"", "http://127.0.0.1:" + std::to_string(port), "model"});
    const auto network = unavailable.stream(prompt, {}, [](const std::string&) { return true; });
    require(!network.ok() && network.error->code == ErrorCode::Network,
            "SSE connection error not reported as network failure");

    for (bool with_history : {false, true}) {
        FakeStreamServer server(first + done);
        llm_providers::CloudProvider provider({"", server.url(), "model"});
        GenerationConfig config;
        if (!with_history) config.tools = json::array({{{"type", "function"}, {"function", {{"name", "f"}, {"parameters", json::object()}}}}});
        const std::vector<Message> request = with_history
            ? std::vector<Message>{{Role::Assistant, std::nullopt, {{"call-a", "f", "{}"}}, std::nullopt},
                                   {Role::Tool, "{}", {}, "call-a"}}
            : prompt;
        int callbacks = 0;
        const auto response = provider.stream(request, config, [&callbacks](const std::string&) { ++callbacks; return true; });
        require(response.ok() && server.request_count() == 1 && callbacks == 1,
                "Tool definitions or closed tool history were not accepted for SSE");
    }
    {
        FakeStreamServer server(first + done);
        llm_providers::CloudProvider provider({"", server.url(), "model"});
        int polls = 0;
        const auto cancelled = provider.stream(prompt, {}, [](const std::string&) { return true; }, [&polls] { return ++polls == 1; });
        require(!cancelled.ok() && cancelled.error->code == ErrorCode::Cancelled && server.request_count() == 0,
                "Pre-request stop callback did not cancel before network access");
    }
    {
        const std::string tool_only = sse_data(R"({"choices":[{"delta":{"tool_calls":[{"index":0,"id":"cancel","type":"function","function":{"name":"count","arguments":"{}"}}]}}]})") +
            sse_data(R"({"choices":[{"delta":{},"finish_reason":"tool_calls"}]})") + done;
        FakeStreamServer server(tool_only);
        llm_providers::CloudProvider provider({"", server.url(), "model"});
        llm_tools::ToolRegistry registry;
        int executions = 0;
        registry.register_tool<CounterArguments>("count", "Count", [&executions](CounterArguments&) { return ++executions; });
        int text_callbacks = 0;
        const std::vector<Message> history{{Role::System, "system"}};
        const auto result = llm_orchestrator::run_tool_turn_stream(provider, registry, history, "run",
            [&text_callbacks](const std::string&) { ++text_callbacks; return true; }, {},
            [&server] { return server.request_count() > 0; });
        require(!result.response.ok() && result.response.error->code == ErrorCode::Cancelled &&
                server.request_count() == 1 && text_callbacks == 0 && executions == 0 &&
                !result.response.assistant_message && result.history.size() == history.size(),
                "Cancellation during tool-only SSE stream accepted or executed the unfinished batch");
    }
    {
        const auto call = [](int index, const char* id, const char* arguments) {
            return sse_data(json{{"choices", json::array({{{"delta", {{"tool_calls", json::array({
                json{{"index", index}, {"id", id}, {"type", "function"},
                     {"function", {{"name", "count"}, {"arguments", arguments}}}}})}}}}})}}.dump());
        };
        const std::string first_response = sse_data(R"({"choices":[{"delta":{"content":"working"}}]})") +
            call(8, "bad-json", "{") + call(2, "good", "{}") + call(8, "bad-json", "") +
            sse_data(R"({"choices":[{"delta":{},"finish_reason":"tool_calls"}]})") + done;
        const std::string second_response = sse_data(R"({"choices":[{"delta":{"content":"done"},"finish_reason":"stop"}]})") + done;
        FakeStreamServer server(std::vector<std::string>{first_response, second_response}, 200, 3);
        llm_providers::CloudProvider provider({"", server.url(), "model"});
        llm_tools::ToolRegistry registry;
        int executions = 0;
        registry.register_tool<CounterArguments>("count", "Count", [&executions](CounterArguments&) { return ++executions; });
        std::string visible;
        const std::vector<Message> history{{Role::System, "system"}};
        const auto result = llm_orchestrator::run_tool_turn_stream(provider, registry, history, "run",
            [&visible](const std::string& chunk) { visible += chunk; return true; });
        require(result.response.ok() && result.response.text == "done" && visible == "workingdone" && executions == 1 &&
                result.model_requests == 2 && result.history.size() == 6 &&
                result.history[2].content == "working" && result.history[2].tool_calls[0].id == "good" &&
                result.history[2].tool_calls[1].id == "bad-json" &&
                result.history[3].tool_call_id == "good" && result.history[4].tool_call_id == "bad-json" &&
                json::parse(*result.history[4].content).at("error").at("code") == "invalid_json",
                "SSE tool batch did not execute/close atomically before the next streamed request");
        const auto second_request = json::parse(server.request(1).body).at("messages");
        require(second_request.size() == 5 && second_request[2].at("tool_calls").size() == 2 &&
                second_request[3].at("tool_call_id") == "good" && second_request[4].at("tool_call_id") == "bad-json",
                "Next SSE request did not receive the complete closed call/result history");
    }
}

class FixedProvider : public IProvider {
public:
    explicit FixedProvider(Response response) : response_(std::move(response)) {}
    Response generate(const std::vector<Message>&, const GenerationConfig&) override { return response_; }
    Response stream(const std::vector<Message>&, const GenerationConfig&, StreamCallback, StopCallback should_stop = {}) override {
        ++stream_calls;
        if (should_stop && should_stop()) {
            Response cancelled;
            cancelled.error = Error{ErrorCode::Cancelled, "cancelled", std::nullopt};
            return cancelled;
        }
        return response_;
    }
    std::string get_provider_name() const override { return "test"; }
    int stream_calls = 0;
private:
    Response response_;
};

void legacy_tests() {
    struct CoutRedirect {
        std::ostringstream captured;
        std::streambuf* previous = std::cout.rdbuf(captured.rdbuf());
        ~CoutRedirect() { std::cout.rdbuf(previous); }
    } redirect;
    llm_orchestrator::FallbackOrchestrator fallback;
    check_error(fallback.generate(prompt, {}), ErrorCode::InvalidConfiguration);
    Response failure;
    failure.error = Error{ErrorCode::Network, "failed", std::nullopt};
    fallback.add_provider(std::make_shared<FixedProvider>(failure));
    Response success;
    success.text = "Ошибка — часть нормального ответа";
    fallback.add_provider(std::make_shared<FixedProvider>(success));
    const auto result = fallback.generate(prompt, {});
    require(result.ok() && result.text == success.text, "Legacy adapter ignored explicit error contract");
    require(redirect.captured.str().empty(), "Legacy adapter wrote diagnostics to stdout");

    Response stream_success;
    stream_success.assistant_message = Message{Role::Assistant, "done", {}, std::nullopt};
    llm_orchestrator::FallbackOrchestrator stream_fallback;
    auto first = std::make_shared<FixedProvider>(stream_success);
    auto second = std::make_shared<FixedProvider>(stream_success);
    stream_fallback.add_provider(first);
    stream_fallback.add_provider(second);
    int polls = 0;
    const auto cancelled = stream_fallback.stream(prompt, {}, [](const std::string&) { return true; },
        [&polls] { return ++polls == 2; });
    require(!cancelled.ok() && cancelled.error->code == ErrorCode::Cancelled &&
            first->stream_calls == 1 && second->stream_calls == 0,
            "Fallback did not forward cancellation or switched providers after it");
}
} // namespace

int main(int argc, char* argv[]) {
    try {
        const std::string group = argc == 2 ? argv[1] : "all";
        if (group == "wire" || group == "all") wire_tests();
        if (group == "protocol" || group == "all") protocol_tests();
        if (group == "network" || group == "all") network_tests();
        if (group == "stream" || group == "all") stream_tests();
        if (group == "legacy" || group == "all") legacy_tests();
        std::cout << group << " provider tests passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
