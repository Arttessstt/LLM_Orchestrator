#include "CloudProvider.hpp"
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

int main(int argc, char* argv[]) {
    if (argc != 2 || std::string(argv[1]).empty()) {
        std::cerr << "Usage: cloud_model_smoke <model>\n";
        return 2;
    }
    const char* key = std::getenv("GROQ_API_KEY");
    if (!key || !*key) {
        std::cerr << "FAIL [configuration]\n";
        return 2;
    }
    llm_providers::CloudProvider client({key, "https://api.groq.com/openai/v1", argv[1]});
    const std::vector<llm_core::Message> prompt{{llm_core::Role::User, "Reply with one word: amber."}};
    const auto response = client.generate(prompt);
    if (!response.ok() || response.text.empty()) {
        std::cerr << "FAIL [" << (response.error ? llm_core::error_code_name(response.error->code) : "response") << "]\n";
        return 1;
    }
    std::cout << "PASS: generate\n";
    auto history = prompt;
    history.push_back({llm_core::Role::Assistant, response.text});
    history.push_back({llm_core::Role::User, "Repeat the word you just returned."});
    const auto continued = client.generate(history);
    if (!continued.ok() || continued.text.empty()) return 1;
    std::cout << "PASS: two-turn history\n";
    std::string chunks;
    const auto streamed = client.stream(prompt, [&chunks](const std::string& chunk) { chunks += chunk; });
    if (!streamed.ok() || streamed.text.empty() || chunks != streamed.text) return 1;
    std::cout << "PASS: stream\n";
    return 0;
}
