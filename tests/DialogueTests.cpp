#include "Dialogue.hpp"
#include "httplib.h"
#include "json.hpp"
#include <iostream>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <vector>

namespace {
using json = nlohmann::json;
void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}
std::string event(const std::string& data) { return "data: " + data + "\r\n\r\n"; }
std::string answer(const std::string& text) {
    const json content{{"choices", json::array({json{{"delta", {{"content", text}}}, {"finish_reason", nullptr}}})}};
    const json finish{{"choices", json::array({json{{"delta", json::object()}, {"finish_reason", "stop"}}})}};
    return event(content.dump()) + event(finish.dump()) + event("[DONE]");
}
class Server {
public:
    explicit Server(std::vector<std::pair<int, std::string>> replies) : replies_(std::move(replies)) {
        server_.Post("/v1/chat/completions", [this](const httplib::Request& request, httplib::Response& response) {
            std::lock_guard lock(mutex_);
            requests_.push_back(json::parse(request.body));
            const auto& [status, body] = replies_.at(requests_.size() - 1);
            response.status = status;
            response.set_content(body, "text/event-stream");
        });
        port_ = server_.bind_to_any_port("127.0.0.1");
        if (port_ <= 0) throw std::runtime_error("bind failed");
        worker_ = std::thread([this] { server_.listen_after_bind(); });
        server_.wait_until_ready();
    }
    ~Server() { server_.stop(); worker_.join(); }
    llm_providers::CloudProvider client() const {
        return llm_providers::CloudProvider({"", "http://127.0.0.1:" + std::to_string(port_) + "/v1", "test-model"});
    }
    std::vector<json> requests() const { std::lock_guard lock(mutex_); return requests_; }
private:
    httplib::Server server_;
    std::thread worker_;
    mutable std::mutex mutex_;
    std::vector<std::pair<int, std::string>> replies_;
    std::vector<json> requests_;
    int port_ = 0;
};
void dialogue_history() {
    Server server({{200, answer("first answer")}, {429, R"({"error":{"message":"Context limit"}})"},
                   {200, event(json{{"choices", json::array({json{{"delta", {{"content", "partial answer"}}},
                       {"finish_reason", "length"}}})}}.dump())},
                   {200, answer("new answer")}});
    auto provider = server.client();
    std::istringstream input("\n \t \nПервый вопрос\nfailed question\nthird question\n /clear \r\nnew question\n /exit \r\nnever sent\n");
    std::ostringstream output, errors;
    require(llm_console::run_dialogue(provider, input, output, errors) == 0, "Dialogue failed");
    const auto requests = server.requests();
    require(requests.size() == 4, "Commands/blank lines/exit sent to provider");
    const auto& first = requests[0].at("messages");
    require(first.size() == 2 && first[0].at("role") == "system" && first[0].at("content") == "Отвечай по-русски",
            "Missing system prompt");
    require(first[1].at("role") == "user" && first[1].at("content") == "Первый вопрос", "First question missing");
    const auto& second = requests[1].at("messages");
    require(second.size() == 4 && second[2].at("content") == "first answer" && second[3].at("content") == "failed question",
            "Previous exchange not preserved");
    const auto& third = requests[2].at("messages");
    require(third.size() == 4 && third[2].at("role") == "assistant" && third[2].at("content") == "first answer" &&
            third[3].at("role") == "user" && third[3].at("content") == "third question",
            "Incomplete exchange leaked into history");
    const auto& reset = requests[3].at("messages");
    require(reset.size() == 2 && reset[0].at("content") == "Отвечай по-русски" && reset[1].at("content") == "new question",
            "Clear did not restore system prompt");
    require(output.str().find("История очищена") != std::string::npos, "No clear feedback");
    require(output.str().find("partial answer") != std::string::npos, "Partial output from failed stream was not displayed");
    require(errors.str().find("HTTP 429") != std::string::npos && errors.str().find("Context limit") != std::string::npos,
            "Structured error lost");
}
void end_of_input() {
    Server server({{200, answer("")}});
    auto provider = server.client();
    std::istringstream input("last question");
    std::ostringstream output, errors;
    require(llm_console::run_dialogue(provider, input, output, errors) == 0, "EOF must exit normally");
    require(server.requests().size() == 1 && errors.str().empty(), "EOF lost final question");
    std::istringstream empty;
    require(llm_console::run_dialogue(provider, empty, output, errors) == 0, "Empty input failed");
    require(server.requests().size() == 1, "Empty input caused request");
    std::istringstream broken;
    broken.setstate(std::ios::badbit);
    require(llm_console::run_dialogue(provider, broken, output, errors) == 1, "Read error ignored");
}
}
int main() {
    try { dialogue_history(); end_of_input(); std::cout << "Dialogue tests passed\n"; return 0; }
    catch (const std::exception& error) { std::cerr << error.what() << '\n'; return 1; }
}
