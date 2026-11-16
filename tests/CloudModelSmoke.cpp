#include "CloudProvider.hpp"
#include "ProviderRouter.hpp"

#include <charconv>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace {
void print_failure(const llm_core::Error* error, std::optional<std::string> profile = std::nullopt) {
    std::cerr << "FAIL [" << (error ? llm_core::error_code_name(error->code) : "configuration") << "]";
    if (error && error->http_status) std::cerr << " HTTP " << *error->http_status;
    if (profile) std::cerr << " profile=" << *profile;
    std::cerr << '\n';
}

bool success(const llm_core::Response& response, const char* stage,
             const std::optional<std::string>& profile,
             std::optional<std::string_view> expected_profile = std::nullopt) {
    if (!response.ok()) {
        print_failure(&*response.error, profile);
        return false;
    }
    if (response.text.empty() || !response.assistant_message) {
        print_failure(nullptr, profile);
        return false;
    }
    if (expected_profile && (!profile || *profile != *expected_profile)) {
        print_failure(nullptr, profile);
        return false;
    }
    std::cout << "PASS: " << stage;
    if (profile) std::cout << " (" << *profile << ')';
    std::cout << '\n';
    return true;
}
} // namespace

int main(int argc, char* argv[]) {
    if (argc != 3 || std::string(argv[1]).empty()) {
        std::cerr << "Usage: cloud_model_smoke <model> <closed-loopback-port>\n";
        return 2;
    }
    unsigned port = 0;
    const std::string port_text(argv[2]);
    const auto parsed = std::from_chars(port_text.data(), port_text.data() + port_text.size(), port);
    if (parsed.ec != std::errc{} || parsed.ptr != port_text.data() + port_text.size() || port == 0 || port > 65535) {
        std::cerr << "FAIL [configuration]\n";
        return 2;
    }
    const char* environment_key = std::getenv("GROQ_API_KEY");
    if (!environment_key || !*environment_key) {
        std::cerr << "FAIL [configuration]\n";
        return 2;
    }

    const std::string model(argv[1]);
    llm_core::GenerationConfig generation;
    generation.temperature = 0.5f;
    generation.max_tokens = 256;
    generation.reasoning_effort = "none";
    const llm_core::ClientConfig local_config{"", "http://127.0.0.1:" + std::to_string(port) + "/v1", model};
    const llm_core::ClientConfig cloud_config{environment_key, "https://api.groq.com/openai/v1", model};
    auto local = std::make_shared<llm_providers::CloudProvider>(local_config);
    auto cloud = std::make_shared<llm_providers::CloudProvider>(cloud_config);
    llm_orchestrator::ProviderRouter router;
    if (const auto error = router.configure_chain({{"local", local}, {"groq", cloud}})) {
        print_failure(&*error);
        return 1;
    }

    const std::vector<llm_core::Message> prompt = {{llm_core::Role::User, "Remember the word amber. Reply with one word."}};
    const auto fallback_response = router.generate(prompt, generation);
    if (!success(fallback_response, "generate fallback", router.successful_profile_id(), "groq")) return 1;

    if (const auto error = router.configure_chain({{"groq", cloud}})) {
        print_failure(&*error);
        return 1;
    }
    std::string streamed_text;
    const auto stream_response = router.stream(
        {{llm_core::Role::User, "Reply with one short word: STREAM."}}, generation,
        [&streamed_text](const std::string& chunk) { streamed_text += chunk; return true; });
    if (!stream_response.ok()) {
        success(stream_response, "stream", router.successful_profile_id(), "groq");
        return 1;
    }
    if (stream_response.text.empty() || streamed_text != stream_response.text) {
        print_failure(nullptr, router.successful_profile_id());
        return 1;
    }
    if (!success(stream_response, "stream", router.successful_profile_id(), "groq")) return 1;

    auto second_turn = prompt;
    second_turn.push_back(*fallback_response.assistant_message);
    second_turn.push_back({llm_core::Role::User, "What word did I ask you to remember? Reply with one word."});
    const auto second_response = router.generate(second_turn, generation);
    if (!success(second_response, "two-turn history generate", router.successful_profile_id(), "groq")) return 1;
    return 0;
}
