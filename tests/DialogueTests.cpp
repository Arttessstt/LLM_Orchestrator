#include "Dialogue.hpp"
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace {
void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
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
                              llm_core::StreamCallback callback) override {
        auto response = generate(prompt, config);
        if (!response.text.empty() && !callback(response.text)) {
            response.error = llm_core::Error{llm_core::ErrorCode::Cancelled, "cancelled", std::nullopt};
        }
        return response;
    }
    std::string get_provider_name() const override { return "RecordingProvider"; }
};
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
    require(first.size() == 2 && first[0].role == Role::System && !first[0].content.empty(),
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
} // namespace
int main() {
    try {
        dialogue_history();
        end_of_input();
        std::cout << "Dialogue tests passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
