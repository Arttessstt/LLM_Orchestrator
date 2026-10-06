#include "CloudProvider.hpp"
#include "FallbackOrchestrator.hpp"
#include "httplib.h"
#include "json.hpp"
#include <algorithm>
#include <chrono>
#include <iostream>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>

using json = nlohmann::json;
using namespace llm_core;

namespace {
void require(bool value, const char* message) {
    if (!value) throw std::runtime_error(message);
}
const std::vector<Message> prompt = {{Role::System, "system"}, {Role::User, "user"},
                                     {Role::Assistant, "assistant"}};

struct CapturedRequest { std::string path; std::string body; std::string authorization; };

class FakeServer {
public:
    explicit FakeServer(std::string body, int status = 200) {
        server_.Post(".*", [this, body = std::move(body), status](const httplib::Request& req, httplib::Response& res) {
            {
                std::lock_guard lock(mutex_);
                requests_.push_back({req.path, req.body, req.get_header_value("Authorization")});
            }
            res.status = status;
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
    int port_ = 0;
};

class FakeStreamServer {
public:
    explicit FakeStreamServer(std::string body, int status = 200, std::size_t fragment_size = 7,
                              bool truncate = false)
        : body_(std::move(body)), status_(status), fragment_size_(fragment_size), truncate_(truncate) {
        server_.Post(".*", [this](const httplib::Request& req, httplib::Response& res) {
            {
                std::lock_guard lock(mutex_);
                requests_.push_back({req.path, req.body, req.get_header_value("Authorization")});
            }
            res.status = status_;
            if (status_ != 200) {
                res.set_content(body_, "application/json");
                return;
            }
            if (truncate_) {
                res.set_content_provider(body_.size() + 64, "text/event-stream",
                    [this](std::size_t, std::size_t, httplib::DataSink& sink) {
                        sink.write(body_.data(), body_.size());
                        return false;
                    });
                return;
            }
            res.set_chunked_content_provider("text/event-stream",
                [this](std::size_t offset, httplib::DataSink& sink) {
                    if (offset >= body_.size()) {
                        sink.done();
                        return true;
                    }
                    const auto count = (std::min)(fragment_size_, body_.size() - offset);
                    if (!sink.write(body_.data() + offset, count)) return false;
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
    CapturedRequest request() {
        std::lock_guard lock(mutex_);
        return requests_.at(0);
    }
private:
    httplib::Server server_;
    std::thread worker_;
    std::mutex mutex_;
    std::vector<CapturedRequest> requests_;
    std::string body_;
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
    require(response.ok() && response.text.find("Ошибка") != std::string::npos, "Valid text treated as error");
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
}

void check_error(const Response& response, ErrorCode code) {
    require(!response.ok() && response.error->code == code, "Wrong error category");
    require(response.text.empty(), "Error leaked into generated text");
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
}

std::string sse_data(const std::string& json_text) { return "data: " + json_text + "\r\n\r\n"; }

void stream_tests() {
    const std::string first = sse_data(R"({"id":"chunk","model":"stream-model","choices":[{"delta":{"content":"Привет "}}]})");
    const std::string second = sse_data(R"({"choices":[{"delta":{"content":"мир"}}]})");
    const std::string finish = sse_data(R"({"choices":[{"delta":{},"finish_reason":"stop"}]})");
    const std::string usage = sse_data(R"({"choices":[],"usage":{"prompt_tokens":4,"completion_tokens":3}})");
    const std::string done = "data: [DONE]\r\n\r\n";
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
    }
    {
        const auto interrupted = first + "data: {\"choices\":[";
        FakeStreamServer server(interrupted, 200, 13, true);
        llm_providers::CloudProvider provider({"", server.url(), "model"});
        const auto result = provider.stream(prompt, {}, [](const std::string&) { return true; });
        require(!result.ok() && result.error->code == ErrorCode::Network && result.text == "Привет ",
                "Mid-stream network interruption was not reported with partial text");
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
}

class FixedProvider : public IProvider {
public:
    explicit FixedProvider(Response response) : response_(std::move(response)) {}
    Response generate(const std::vector<Message>&, const GenerationConfig&) override { return response_; }
    Response stream(const std::vector<Message>&, const GenerationConfig&, StreamCallback) override { return response_; }
    std::string get_provider_name() const override { return "test"; }
private:
    Response response_;
};

void legacy_tests() {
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
