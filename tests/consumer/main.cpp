#include <CloudProvider.hpp>
#include <ConfigLoader.hpp>
#include <string>
#include <vector>

int main(int argc, char* argv[]) {
    if (argc != 2) return 6;
    const auto loaded = llm_core::load_config_file(argv[1]);
    if (!loaded.ok() || loaded.config.base_url.empty() || loaded.config.model_name.empty()) return 7;

    llm_providers::CloudProvider client(loaded.config);
    const std::vector<llm_core::Message> prompt{{llm_core::Role::User, "consumer test"}};
    const auto generated = client.generate(prompt);
    if (!generated.ok() || generated.text.empty()) return 1;

    std::string chunks;
    const auto streamed = client.stream(prompt, [&chunks](const std::string& chunk) { chunks += chunk; });
    if (!streamed.ok() || streamed.text.empty() || chunks != streamed.text) return 2;

    llm_providers::CloudProvider invalid({"", "invalid-url", "model"});
    const auto failure = invalid.generate(prompt);
    if (failure.ok() || !failure.error || failure.error->code != llm_core::ErrorCode::InvalidConfiguration) return 3;
    return 0;
}
